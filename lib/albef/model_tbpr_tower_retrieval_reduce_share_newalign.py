from functools import partial
from .tbpr_vit import VisionTransformer
from .xbert import BertConfig, BertModel, BertOnlyMLMHead

import torch
from torch import nn
import torch.nn.functional as F
import random

from ..models.bridgetower.modeling_bridgetower import (
    BridgeTowerBertCrossLayer,
    BridgeTowerPooler,
    BridgeTowerLinkTower,
)

from ..models.bridgetower.configuration_bridgetower import (
    BridgeTowerConfig
)

from ..models.losses import global_align_loss

def get_selected_idx(semantic_list,input_ids):
    semantic_index_list = [[] for i in range(len(semantic_list))]
    for i_part,semantic in enumerate(semantic_list):
        search = 0
        for attr in semantic:
            index_selected = torch.nonzero(input_ids == attr)
            if index_selected.shape[0] == 0:
                pass
            else:
                semantic_index_list[i_part].append((search,index_selected))
                #break
            search += 1
    return semantic_index_list


class DSSAM(nn.Module):
    def __init__(self,                 
                 text_encoder = None,
                 tokenizer = None,
                 config = None,   
                 semantic_list = None  
                 ):
        super().__init__()
        self.tokenizer = tokenizer 
        self.distill = config['distill']
        embed_dim = config['embed_dim']        
        vision_width = config['vision_width']  
        self.visual_encoder = VisionTransformer(
            img_size=(config['image_res_width'],config['image_res_height']), patch_size=(16,16), embed_dim=768, depth=12, num_heads=12, 
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))    

        bert_config = BertConfig.from_json_file(config['bert_config'])
        self.text_encoder = BertModel.from_pretrained(text_encoder, config=bert_config, add_pooling_layer=False)      
        self.mlm_head = BertOnlyMLMHead(bert_config)

        text_width = self.text_encoder.config.hidden_size
        self.vision_proj = nn.Linear(vision_width, embed_dim)
        self.text_proj = nn.Linear(text_width, embed_dim)   

        self.vision_proj_c = nn.Linear(768, embed_dim)
        self.text_proj_c = nn.Linear(768, embed_dim) 
        
        self.temp = nn.Parameter(torch.ones([]) * config['temp'])   
        self.queue_size = config['queue_size']
        self.momentum = config['momentum']  
        self.itm_head = nn.Linear(text_width, 2) 
        
        # create momentum models
        self.visual_encoder_m = VisionTransformer(
            img_size=(config['image_res_width'],config['image_res_height']), patch_size=(16,16), embed_dim=768, depth=12, num_heads=12, 
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6)) 
        self.vision_proj_m = nn.Linear(vision_width, embed_dim)
        self.text_encoder_m = BertModel.from_pretrained(text_encoder, config=bert_config, add_pooling_layer=False)           
        self.text_proj_m = nn.Linear(text_width, embed_dim)   

        self.model_pairs = [[self.visual_encoder,self.visual_encoder_m],
                            [self.vision_proj,self.vision_proj_m],
                            [self.text_encoder,self.text_encoder_m],
                            [self.text_proj,self.text_proj_m],
                           ]
        self.copy_params()

        # create the queue
        self.register_buffer("image_queue", torch.randn(embed_dim, self.queue_size))
        self.register_buffer("text_queue", torch.randn(embed_dim, self.queue_size))
        self.register_buffer("idx_queue", torch.full((1,self.queue_size),-100))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))  

        self.image_queue = nn.functional.normalize(self.image_queue, dim=0)
        self.text_queue = nn.functional.normalize(self.text_queue, dim=0)

        bridge_config = BridgeTowerConfig.from_pretrained(config['bridge_path'])

        self.token_type_embeddings = nn.Embedding(2, bridge_config.hidden_size)

        ## bridge tower Model
        if bridge_config.share_cross_modal_transformer_layers:
            self.cross_modal_text_transform = nn.Linear(bridge_config.hidden_size, bridge_config.hidden_size)
            self.cross_modal_image_transform = nn.Linear(bridge_config.hidden_size, bridge_config.hidden_size)
        else:
            self.cross_modal_text_transform = nn.ModuleList(
                [nn.Linear(bridge_config.hidden_size, bridge_config.hidden_size) for _ in range(bridge_config.num_hidden_layers)]
            )
            self.cross_modal_image_transform = nn.ModuleList(
                [nn.Linear(bridge_config.hidden_size, bridge_config.hidden_size) for _ in range(bridge_config.num_hidden_layers)]
            )

        text_config = bridge_config.text_config

        # gated fusion
        self.image_gate_dense = nn.ModuleList(
            [nn.Linear(bridge_config.hidden_size*2, bridge_config.hidden_size) for _ in range(bridge_config.num_hidden_layers)]
        )
        self.text_gate_dense = nn.ModuleList(
            [nn.Linear(bridge_config.hidden_size*2, bridge_config.hidden_size) for _ in range(bridge_config.num_hidden_layers)]
        )

        self.sigmoid = nn.Sigmoid()

        self.cross_modal_image_layers = nn.ModuleList(
            [BridgeTowerBertCrossLayer(text_config) for _ in range(bridge_config.num_hidden_layers)]
        )
        # self.cross_modal_text_layers = nn.ModuleList(
        #     [BridgeTowerBertCrossLayer(text_config) for _ in range(bridge_config.num_hidden_layers)]
        # )

        # Class token => Linear => Tanh
        self.cross_modal_image_pooler = BridgeTowerPooler(bridge_config)
        self.cross_modal_text_pooler = BridgeTowerPooler(bridge_config)

        # Initialize BridgeTower Components
        self.cross_modal_text_layernorm = nn.LayerNorm(bridge_config.hidden_size, eps=bridge_config.layer_norm_eps)
        self.cross_modal_image_layernorm = nn.LayerNorm(bridge_config.hidden_size, eps=bridge_config.layer_norm_eps)

        if bridge_config.share_link_tower_layers:
            self.cross_modal_text_link_tower = BridgeTowerLinkTower(bridge_config)
            self.cross_modal_image_link_tower = BridgeTowerLinkTower(bridge_config)
        else:
            self.cross_modal_text_link_tower = nn.ModuleList(
                [BridgeTowerLinkTower(bridge_config) for _ in range(bridge_config.num_hidden_layers - 1)]
            )
            self.cross_modal_image_link_tower = nn.ModuleList(
                [BridgeTowerLinkTower(bridge_config) for _ in range(bridge_config.num_hidden_layers - 1)]
            )

        self.itm_weight = config['itm_weight'] if "itm_weight" in config.keys() else 1.0
        self.ita_weight = config['ita_weight'] if "ita_weight" in config.keys() else 1.0
        self.align_weight = config['align_weight'] if "align_weight" in config.keys() else 1.0
        #self.sdm_weight = config['sdm_weight'] if "sdm_weight" in config.keys() else 1.0
        self.mlm_weight = config['mlm_weight'] if "mlm_weight" in config.keys() else 1.0
        #self.cls_weight = config['cls_weight'] if "cls_weight" in config.keys() else 0.5
        self.mlm_prob = config['mlm_prob'] if "mlm_prob" in config.keys() else 0.15

        self.semantic_list = semantic_list

        self.semantic_f_text_pool = [[[torch.randn(1,vision_width)] for i in semantic] for semantic in semantic_list]
        self.semantic_f_img_pool = [[[torch.randn(1,text_width)] for i in semantic] for semantic in semantic_list]
        self.token_length = config['token_length'] if "token_length" in config.keys() else 8
        self.mask_num = config['mask_num'] if "mask_num" in config.keys() else 1
        
        # sim_weight_t = 0.6
        self.sim_weight_t = config['sim_weight_t'] if "sim_weight_t" in config.keys() else 0.6


    def forward(self, 
            image, 
            input_ids, 
            attention_mask,
            same_input_ids, 
            same_attention_mask, 
            idx, 
            alpha=0.4
        ):
        
        #image_embeds = self.visual_encoder(image) \
        split_index = 7
        origin_attention_mask = attention_mask

        # get visual token
        ######################### visual begin
        B = image.shape[0]
        image_embeds = self.visual_encoder.patch_embed(image)

        cls_tokens = self.visual_encoder.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        image_embeds = torch.cat((cls_tokens, image_embeds), dim=1)
  
        image_embeds = image_embeds + self.visual_encoder.pos_embed[:,:image_embeds.size(1),:]
        image_embeds = self.visual_encoder.pos_drop(image_embeds)

        for i,blk in enumerate(self.visual_encoder.blocks[:split_index]):
            image_embeds = blk(image_embeds, False)
            #print(i)
        #x = self.norm(x)

        pixel_mask = torch.ones(
            (image_embeds.size(0), image_embeds.size(1)),
            dtype=torch.long,
            device=input_ids.device,
        )
        extend_image_masks = pixel_mask[:,None,None,:]

        ########### text embeddings
        token_type_ids=None
        position_ids=None
        head_mask=None
        inputs_embeds=None
        encoder_embeds=None
        encoder_hidden_states=None
        encoder_attention_mask=None
        past_key_values=None
        use_cache=None
        output_attentions=None
        output_hidden_states=None
        return_dict=None
        is_decoder=False
        mode='text'

        output_attentions = output_attentions if output_attentions is not None else self.text_encoder.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.text_encoder.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.text_encoder.config.use_return_dict

        if is_decoder:
            use_cache = use_cache if use_cache is not None else self.text_encoder.config.use_cache
        else:
            use_cache = False

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            input_shape = input_ids.size()
            batch_size, seq_length = input_shape
            device = input_ids.device
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
            batch_size, seq_length = input_shape
            device = inputs_embeds.device
        elif encoder_embeds is not None:    
            input_shape = encoder_embeds.size()[:-1]
            batch_size, seq_length = input_shape 
            device = encoder_embeds.device
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds or encoder_embeds")
        
        # past_key_values_length
        past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0

        if attention_mask is None:
            attention_mask = torch.ones(((batch_size, seq_length + past_key_values_length)), device=device)
        if token_type_ids is None:
            token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=device)

        # We can provide a self-attention mask of dimensions [batch_size, from_seq_length, to_seq_length]
        # ourselves in which case we just need to make it broadcastable to all heads.
        extended_attention_mask: torch.Tensor = self.text_encoder.get_extended_attention_mask(attention_mask, input_shape, 
                                                                                 device, is_decoder)

        # If a 2D or 3D attention mask is provided for the cross-attention
        # we need to make broadcastable to [batch_size, num_heads, seq_length, seq_length]
        if encoder_hidden_states is not None:
            if type(encoder_hidden_states) == list:
                encoder_batch_size, encoder_sequence_length, _ = encoder_hidden_states[0].size()
            else:
                encoder_batch_size, encoder_sequence_length, _ = encoder_hidden_states.size()
            encoder_hidden_shape = (encoder_batch_size, encoder_sequence_length)
            
            if type(encoder_attention_mask) == list:
                encoder_extended_attention_mask = [self.text_encoder.invert_attention_mask(mask) for mask in encoder_attention_mask]
            elif encoder_attention_mask is None:
                encoder_attention_mask = torch.ones(encoder_hidden_shape, device=device)
                encoder_extended_attention_mask = self.text_encoder.invert_attention_mask(encoder_attention_mask)
            else:    
                encoder_extended_attention_mask = self.text_encoder.invert_attention_mask(encoder_attention_mask)
        else:
            encoder_extended_attention_mask = None

        # Prepare head mask if needed
        # 1.0 in head_mask indicate we keep the head
        # attention_probs has shape bsz x n_heads x N x N
        # input head_mask has shape [num_heads] or [num_hidden_layers x num_heads]
        # and head_mask is converted to shape [num_hidden_layers x batch x num_heads x seq_length x seq_length]
        head_mask = self.text_encoder.get_head_mask(head_mask, self.text_encoder.config.num_hidden_layers)
        
        if encoder_embeds is None:
            embedding_output = self.text_encoder.embeddings(
                input_ids=input_ids,
                position_ids=position_ids,
                token_type_ids=token_type_ids,
                inputs_embeds=inputs_embeds,
                past_key_values_length=past_key_values_length,
            )
        else:
            embedding_output = encoder_embeds

        ############## run bridge tower feature
        all_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None
        all_cross_attentions = () if output_attentions and self.text_encoder.encoder.config.add_cross_attention else None

        next_decoder_cache = () if use_cache else None

        if mode=='text': 
            start_layer = 0
            output_layer = self.text_encoder.config.fusion_layer
        
        text_embeds = embedding_output
        attention_mask = extended_attention_mask
        encoder_attention_mask = encoder_extended_attention_mask
        extend_text_masks = extended_attention_mask

        ######### begin feature
        layer_head_mask = head_mask[0] if head_mask is not None else None
        past_key_value = past_key_values[0] if past_key_values is not None else None

        #print(0)
        layer_outputs = self.text_encoder.encoder.layer[0](
            text_embeds,
            attention_mask,
            layer_head_mask,
            encoder_hidden_states,
            encoder_attention_mask,
            past_key_value,
            output_attentions,
        )
        text_embeds = layer_outputs[0]

        cross_modal_text = self.cross_modal_text_transform(text_embeds)
        text_token_type_embeddings = self.token_type_embeddings(
            torch.zeros(1, dtype=torch.long, device=input_ids.device)
        ).expand_as(cross_modal_text)
        cross_modal_text = self.cross_modal_text_layernorm(cross_modal_text + text_token_type_embeddings)


        image_embeds_with_ln = self.visual_encoder.norm(image_embeds)

        image_token_type_embeddings = self.token_type_embeddings(
            torch.full((1,), 1, dtype=torch.long, device=input_ids.device)
        ).expand_as(image_embeds_with_ln)

        image_embeds_with_ln = self.cross_modal_image_transform(image_embeds_with_ln)
        image_embeds_with_ln = image_embeds_with_ln + image_token_type_embeddings
        cross_modal_image = self.cross_modal_image_layernorm(image_embeds_with_ln)

        layer_outputs_text = self.cross_modal_image_layers[0](
            cross_modal_text,
            cross_modal_image,
            attention_mask=extend_text_masks,
            encoder_attention_mask=extend_image_masks,
            output_attentions=output_attentions,
        )
        cross_text_features = layer_outputs_text[0]
        merge_text = torch.cat([cross_modal_text, cross_text_features], dim=-1)
        gate_text = self.sigmoid(self.text_gate_dense[0](merge_text))
        cross_text_features = (1 - gate_text) * cross_modal_text + gate_text * cross_text_features

        layer_outputs_image = self.cross_modal_image_layers[0](
            cross_modal_image,
            cross_modal_text,
            attention_mask=extend_image_masks,
            encoder_attention_mask=extend_text_masks,
            output_attentions=output_attentions,
        )
        cross_image_features = layer_outputs_image[0]
        merge_image = torch.cat([cross_modal_image, cross_image_features], dim=-1)
        gate_image = self.sigmoid(self.image_gate_dense[0](merge_image))
        cross_image_features = (1 - gate_image) * cross_modal_image + gate_image * cross_image_features
        #########

        ######### bridge tower LOOP
        for i in range(start_layer, output_layer-1):
            ##### TEXT BASE feature
            layer_module = self.text_encoder.encoder.layer[i+1]
            #print(i+1)
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (text_embeds,)

            layer_head_mask = head_mask[i+1] if head_mask is not None else None
            past_key_value = past_key_values[i+1] if past_key_values is not None else None

            if getattr(self.text_encoder.encoder.config, "gradient_checkpointing", False) and self.training:

                if use_cache:
                    # logger.warn(
                    #     "`use_cache=True` is incompatible with `config.gradient_checkpointing=True`. Setting "
                    #     "`use_cache=False`..."
                    # )
                    use_cache = False

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs, past_key_value, output_attentions)

                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(layer_module),
                    text_embeds,
                    attention_mask,
                    layer_head_mask,
                    encoder_hidden_states,
                    encoder_attention_mask,
                )
            else:
                layer_outputs = layer_module(
                    text_embeds,
                    attention_mask,
                    layer_head_mask,
                    encoder_hidden_states,
                    encoder_attention_mask,
                    past_key_value,
                    output_attentions,
                )

            text_embeds = layer_outputs[0]
            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)
            if output_attentions:
                all_self_attentions = all_self_attentions + (layer_outputs[1],)
            
            ###### Image Base Feature
            image_embeds = self.visual_encoder.blocks[split_index+i](image_embeds, False)
            #print(split_index+i)

            ######## cross feature prepare

            ######### prepare cross text feature
            cross_modal_text = self.cross_modal_text_transform(text_embeds)

            text_token_type_embeddings = self.token_type_embeddings(
                torch.zeros(1, dtype=torch.long, device=input_ids.device)
            ).expand_as(cross_modal_text)

            ######### prepare image text feature
            image_embeds_with_ln = self.visual_encoder.norm(image_embeds)
            image_embeds_with_ln = self.cross_modal_image_transform(image_embeds_with_ln)

            image_embeds_with_ln = image_embeds_with_ln + image_token_type_embeddings

            
            ##### 
            text_link_tower = self.cross_modal_text_link_tower[i]
            image_link_tower = self.cross_modal_image_link_tower[i]

            # Bridge layers for textual and visual encoders
            cross_text_features_ = text_link_tower(
                self.cross_modal_text_transform(text_embeds) + text_token_type_embeddings,
                cross_text_features,
                extend_text_masks,
            )
            cross_image_features_ = image_link_tower(image_embeds_with_ln, cross_image_features, extend_image_masks)

            # Cross-modal encoder via bridge layers of textual and visual encoders
            layer_outputs_text = self.cross_modal_image_layers[i + 1](
                cross_text_features_,
                cross_image_features_,
                attention_mask=extend_text_masks,
                encoder_attention_mask=extend_image_masks,
                output_attentions=output_attentions,
            )
            cross_text_features = layer_outputs_text[0]
            merge_text = torch.cat([cross_text_features_, cross_text_features], dim=-1)
            gate_text = self.sigmoid(self.text_gate_dense[i+1](merge_text))
            cross_text_features = (1 - gate_text) * cross_text_features_ + gate_text * cross_text_features


            layer_outputs_image = self.cross_modal_image_layers[i + 1](
                cross_image_features_,
                cross_text_features_,
                attention_mask=extend_image_masks,
                encoder_attention_mask=extend_text_masks,
                output_attentions=output_attentions,
            )
            cross_image_features = layer_outputs_image[0]   
            merge_image = torch.cat([cross_image_features_, cross_image_features], dim=-1)
            gate_image = self.sigmoid(self.image_gate_dense[i+1](merge_image))
            cross_image_features = (1 - gate_image) * cross_image_features_ + gate_image * cross_image_features
            
            # image_embeds = image_embeds * 0.9 + cross_image_features*0.1
            # text_embeds = text_embeds * 0.9 + cross_text_features*0.1
        ##### LOOP End
        text_features, image_features = cross_text_features, cross_image_features
        cls_features_text, cls_features_image = self.get_cls_features(text_features, image_features)
        cls_features_image = F.normalize(self.vision_proj_c(cls_features_image),dim=-1) 
        cls_features_text = F.normalize(self.text_proj_c(cls_features_text),dim=-1) 
        #print(cls_features.shape)
        ##################### bridge tower end

        ######################## visual stop
        image_embeds = self.visual_encoder.norm(image_embeds)
        image_atts = torch.ones(image_embeds.size()[:-1],dtype=torch.long).to(image.device)
        image_atts_pos = image_atts.clone().to(image.device)
        image_atts_pos_random = image_atts.clone().to(image.device)
        image_atts_pos_attr = image_atts.clone().to(image.device)
        image_feat = F.normalize(self.vision_proj(image_embeds[:,0,:]),dim=-1) 

        text_feat = F.normalize(self.text_proj(text_embeds[:,0,:]),dim=-1)                 

        idx = idx.view(-1,1)

        ### My MASK ###
        image_mask = torch.ones_like(image_embeds)

        # 获取数据对应的index
        mask_list = []
        semantic_out = get_selected_idx(self.semantic_list,input_ids)
        # 对于每一条数据
        for idx_item,semantic_item in enumerate(semantic_out):
            pass
            #break
            # 对于数据中的不同语义
            for target,index in semantic_item:
                x,y = index[:,0],index[:,1]
                pool_f = self.semantic_f_img_pool[idx_item][target]
                if pool_f != []:
                    sim_v_v = [F.cosine_similarity(f.to(image_embeds.device),image_embeds[x],dim=-1) for f in pool_f]
                    sim_v_v = torch.cat(sim_v_v,dim=0).mean(dim=0)
                # 对于每个语义的不同条
                for j in range(text_embeds[x,y].shape[0]):
                    self.semantic_f_text_pool[idx_item][target].append(text_embeds[x,y][j].unsqueeze(0))
                    
                    self.semantic_f_img_pool[idx_item][target].append(text_embeds[x,y][j].unsqueeze(0))
                    
                    sim_v_t = F.cosine_similarity(text_embeds[x,y][j].unsqueeze(0),image_embeds[x],dim=-1)
                    if pool_f != []:
                        sim_token_v_t = self.sim_weight_t * sim_v_t + (1-self.sim_weight_t) * sim_v_v.unsqueeze(0)
                    else:
                        sim_token_v_t = self.sim_weight_t * sim_v_t # + (1-model.sim_weight_t) * sim_v_v.unsqueeze(0)
                    
                    value,index = torch.sort(sim_token_v_t)
                    #print(value[:,-self.mask_num:].max())
                    y_pos_text_token = (index[:,-self.mask_num:]).reshape(-1)
                    x_pos_text_token = x
                    # x_pos_text_token = torch.arange(batch_size).long().repeat(self.mask_num).reshape(-1)
                    # find max sim token
                    #image_pos_token = image_embeds[x_pos_text_token,y_pos_text_token]
                    
                    mask_list.append((x_pos_text_token,y_pos_text_token))
                    #image_mask[x_pos_text_token,y_pos_text_token] = torch.zeros_like(image_pos_token)
                    #image_atts_pos[x_pos_text_token,y_pos_text_token] = torch.zeros_like(image_atts_pos[x_pos_text_token,y_pos_text_token])
                    
                self.semantic_f_text_pool[idx_item][target] = self.semantic_f_text_pool[idx_item][target][-self.token_length:]
                self.semantic_f_img_pool[idx_item][target] = self.semantic_f_img_pool[idx_item][target][-self.token_length:]
        
        # set mask_list for single item
        temp_list = []
        for x,y in mask_list:
            for i in range(x.shape[0]):
                temp_list.append((x[i].unsqueeze(0),y[i].unsqueeze(0)))
                #mask_list
        mask_list = temp_list
        mask_list = random.choices(mask_list,k=self.mask_num*batch_size)
        for x,y in mask_list:
            image_atts_pos[x,y] = torch.zeros_like(image_atts_pos[x,y])

        image_mask = image_mask.to(image_embeds.device)
        #print((image_atts_pos==0).sum() // batch_size)
        # mask_num_neg = self.mask_num

        ###### use random mask
        img_len_range = image_embeds.shape[1]
        y_pos = torch.randint(1,img_len_range,(batch_size,self.mask_num)).reshape(-1)
        x_pos = torch.arange(batch_size).long().repeat(self.mask_num).reshape(-1)
        
        image_atts_pos_random[x_pos,y_pos] = torch.zeros_like(image_atts_pos_random[x_pos,y_pos])
        image_atts_pos_random = image_atts_pos_random.to(image_embeds.device)

        # print(token_len)
        # print(mask_list)

        #loss_align = global_align_loss(cls_features_image,cls_features_text,idx) + global_align_loss(image_feat,text_feat,idx)


        # loss_cls_before = instance_loss(
        #     self.projection,
        #     image_feat,
        #     text_feat,
        #     idx.reshape(-1),
        #     epsilon=0.1,
        # )

        idx_all = torch.cat([idx.t(), self.idx_queue.clone().detach()],dim=1)  
        pos_idx = torch.eq(idx, idx_all).float()       
        sim_targets = pos_idx / pos_idx.sum(1,keepdim=True)     

        attention_mask = origin_attention_mask
        with torch.no_grad():
            self._momentum_update()
            image_embeds_m = self.visual_encoder_m(image) 
            image_feat_m = F.normalize(self.vision_proj_m(image_embeds_m[:,0,:]),dim=-1)  
            image_feat_all = torch.cat([image_feat_m.t(),self.image_queue.clone().detach()],dim=1)                                         
            text_output_m = self.text_encoder_m(input_ids, attention_mask = attention_mask,             
                                                return_dict = True, mode = 'text')    
            text_feat_m = F.normalize(self.text_proj_m(text_output_m.last_hidden_state[:,0,:]),dim=-1) 
            text_feat_all = torch.cat([text_feat_m.t(),self.text_queue.clone().detach()],dim=1)

            if self.distill:               
                sim_i2t_m = image_feat_m @ text_feat_all / self.temp 
                sim_t2i_m = text_feat_m @ image_feat_all / self.temp   

                sim_i2t_targets = alpha * F.softmax(sim_i2t_m, dim=1) + (1 - alpha) * sim_targets
                sim_t2i_targets = alpha * F.softmax(sim_t2i_m, dim=1) + (1 - alpha) * sim_targets 

        sim_i2t = image_feat @ text_feat_all / self.temp 
        sim_t2i = text_feat @ image_feat_all / self.temp   

        if self.distill:
            loss_i2t = -torch.sum(F.log_softmax(sim_i2t, dim=1)*sim_i2t_targets,dim=1).mean()
            loss_t2i = -torch.sum(F.log_softmax(sim_t2i, dim=1)*sim_t2i_targets,dim=1).mean() 
        else:
            loss_i2t = -torch.sum(F.log_softmax(sim_i2t, dim=1)*sim_targets,dim=1).mean()
            loss_t2i = -torch.sum(F.log_softmax(sim_t2i, dim=1)*sim_targets,dim=1).mean()   

        loss_ita = (loss_i2t+loss_t2i)/2

        self._dequeue_and_enqueue(image_feat_m, text_feat_m, idx)

        ###=================================###
        # forward the positve image-text pair
        output_pos = self.text_encoder(encoder_embeds = text_embeds, 
                                        attention_mask = attention_mask,
                                        encoder_hidden_states = image_embeds,
                                        encoder_attention_mask = image_atts_pos,      
                                        return_dict = True,
                                        mode = 'fusion',
                                       )            
        with torch.no_grad():
            bs = image.size(0)      
            weights_i2t = F.softmax(sim_i2t[:,:bs]+1e-4,dim=1)
            weights_t2i = F.softmax(sim_t2i[:,:bs]+1e-4,dim=1)

            mask = torch.eq(idx, idx.T)
            weights_i2t.masked_fill_(mask, 0)
            weights_t2i.masked_fill_(mask, 0) 

        # select a negative image for each text
        image_embeds_neg = []    
        for b in range(bs):
            neg_idx = torch.multinomial(weights_t2i[b], 1).item()
            image_embeds_neg.append(image_embeds[neg_idx])
        image_embeds_neg = torch.stack(image_embeds_neg,dim=0)   

        # select a negative text for each image
        text_embeds_neg = []
        text_atts_neg = []
        for b in range(bs):
            neg_idx = torch.multinomial(weights_i2t[b], 1).item()
            text_embeds_neg.append(text_embeds[neg_idx])
            text_atts_neg.append(attention_mask[neg_idx])
        text_embeds_neg = torch.stack(text_embeds_neg,dim=0)   
        text_atts_neg = torch.stack(text_atts_neg,dim=0)      

        text_embeds_all = torch.cat([text_embeds, text_embeds_neg],dim=0)     
        text_atts_all = torch.cat([attention_mask, text_atts_neg],dim=0)     

        image_embeds_all = torch.cat([image_embeds_neg,image_embeds],dim=0)
        image_atts_all = torch.cat([image_atts,image_atts],dim=0)


        #print([i[0].shape[0] for i in mask_list])
        token_len = sum([i[0].shape[0] for i in mask_list])
        #print(token_len)
        mask_num_neg = token_len // batch_size + 1 
        img_len_range = image_embeds.shape[1]
        y_neg = torch.randint(1,img_len_range,(batch_size*2,mask_num_neg)).reshape(-1)
        x_neg = torch.arange(batch_size*2).long().repeat(mask_num_neg).reshape(-1)
        image_neg_token = image_embeds_all[x_neg,y_neg]

        image_mask = torch.ones_like(image_embeds_all)
        image_mask[x_neg,y_neg] = torch.zeros_like(image_neg_token)
        image_mask = image_mask.to(image_embeds_all.device)
        
        image_atts_all[x_neg,y_neg] = torch.zeros_like(image_atts_all[x_neg,y_neg])

        ###### use random mask
        image_atts_neg_random = torch.cat([image_atts,image_atts],dim=0).to(image.device)

        img_len_range = image_embeds.shape[1]
        y_pos = torch.randint(1,img_len_range,(batch_size*2,self.mask_num)).reshape(-1)
        x_pos = torch.arange(batch_size*2).long().repeat(self.mask_num).reshape(-1)
        
        image_atts_neg_random[x_pos,y_pos] = torch.zeros_like(image_atts_neg_random[x_pos,y_pos])
        image_atts_neg_random = image_atts_neg_random.to(image_embeds.device)
                    

        output_neg = self.text_encoder(encoder_embeds = text_embeds_all, 
                                        attention_mask = text_atts_all,
                                        encoder_hidden_states = image_embeds_all,
                                        encoder_attention_mask = image_atts_neg_random,      
                                        return_dict = True,
                                        mode = 'fusion',
                                       )                         

        vl_embeddings = torch.cat([output_pos.last_hidden_state[:,0,:], output_neg.last_hidden_state[:,0,:]],dim=0)

        vl_output = self.itm_head(vl_embeddings) 
        # print(vl_embeddings.shape)  
        # print(vl_output.shape)         

        itm_labels = torch.cat([torch.ones(bs,dtype=torch.long),torch.zeros(2*bs,dtype=torch.long)],
                               dim=0).to(image.device)
        loss_itm = F.cross_entropy(vl_output, itm_labels)  

                #loss_global_align = global_align_loss(image_feat,text_feat,idx)
        # loss_align = global_align_loss(image_feat,cls_features_image,idx) + \
        #         global_align_loss(text_feat,cls_features_text,idx) + \
        #         global_align_loss(image_feat,text_feat,idx) + \
        #         global_align_loss(cls_features_image,cls_features_text,idx)
        loss_align = global_align_loss(image_feat,text_feat,idx)
        

        ###### MLM #########
        labels = input_ids.clone()
        probability_matrix = torch.full(labels.shape, self.mlm_prob)
        input_ids, labels = self.mask(input_ids.detach().clone(), self.text_encoder.config.vocab_size, targets=labels.detach().clone(), probability_matrix=probability_matrix)
        
        mlm_outputs = self.text_encoder(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=None,
            position_ids=None,
            head_mask=None,
            inputs_embeds=None,
            encoder_embeds=None,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=True,
            is_decoder=False,
            mode='multi_modal',
        )

        sequence_output = mlm_outputs[0]
        prediction_scores = self.mlm_head(sequence_output)

        masked_lm_loss = None
        if labels is not None:
            loss_fct = torch.nn.CrossEntropyLoss()  # -100 index = padding token
            masked_lm_loss = loss_fct(prediction_scores.view(-1, self.text_encoder.config.vocab_size), labels.view(-1))
        

        return {
            "loss_ita: ":loss_ita * self.ita_weight,#
            "loss_itm: ":loss_itm * self.itm_weight,#
            #"loss_sdm: ":loss_sdm * self.sdm_weight,
            "loss_mlm: ":masked_lm_loss * self.mlm_weight,
            #"loss_global_align: ":loss_global_align,#
            #"loss_cls_before: ": loss_cls_before * self.cls_weight,
            "loss_align: ": loss_align * self.align_weight #
        }

    def get_cls_features(self, text_features, image_features):
        cls_features_text = self.cross_modal_text_pooler(text_features)
        cls_features_image = self.cross_modal_image_pooler(image_features)
        #return torch.cat([cls_features_text, cls_features_image], dim=-1)
        return cls_features_text, cls_features_image
    

    def mask(self, input_ids, vocab_size, targets=None, masked_indices=None, probability_matrix=None):
        if masked_indices is None:
            masked_indices = torch.bernoulli(probability_matrix).bool()
        masked_indices[input_ids == self.tokenizer.pad_token_id] = False
        masked_indices[input_ids == self.tokenizer.cls_token_id] = False
        if targets is not None:
            targets[~masked_indices] = -100  # We only compute loss on masked tokens
        # 80% of the time, we replace masked input tokens with tokenizer.mask_token ([MASK])
        indices_replaced = torch.bernoulli(torch.full(input_ids.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = self.tokenizer.mask_token_id
        # 10% of the time, we replace masked input tokens with random word
        indices_random = torch.bernoulli(torch.full(input_ids.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(vocab_size, input_ids.shape, dtype=torch.long).to(input_ids.device)
        input_ids[indices_random] = random_words[indices_random]
        # The rest of the time (10% of the time) we keep the masked input tokens unchanged
        if targets is not None:
            return input_ids, targets
        else:
            return input_ids

    @torch.no_grad()    
    def copy_params(self):
        for model_pair in self.model_pairs:           
            for param, param_m in zip(model_pair[0].parameters(), model_pair[1].parameters()):
                param_m.data.copy_(param.data)  # initialize
                param_m.requires_grad = False  # not update by gradient    

            
    @torch.no_grad()        
    def _momentum_update(self):
        for model_pair in self.model_pairs:           
            for param, param_m in zip(model_pair[0].parameters(), model_pair[1].parameters()):
                param_m.data = param_m.data * self.momentum + param.data * (1. - self.momentum)
                
                
    @torch.no_grad()
    def _dequeue_and_enqueue_distributed(self, image_feat, text_feat, idx):
        # gather keys before updating queue
        image_feats = concat_all_gather(image_feat)
        text_feats = concat_all_gather(text_feat)
        idxs = concat_all_gather(idx)

        batch_size = image_feats.shape[0]

        ptr = int(self.queue_ptr)
        assert self.queue_size % batch_size == 0  # for simplicity

        # replace the keys at ptr (dequeue and enqueue)
        self.image_queue[:, ptr:ptr + batch_size] = image_feats.T
        self.text_queue[:, ptr:ptr + batch_size] = text_feats.T
        self.idx_queue[:, ptr:ptr + batch_size] = idxs.T
        ptr = (ptr + batch_size) % self.queue_size  # move pointer

        self.queue_ptr[0] = ptr  

    @torch.no_grad()
    def _dequeue_and_enqueue(self, image_feat, text_feat, idx):
        # gather keys before updating queue
        image_feats = image_feat
        text_feats = text_feat
        idxs = idx

        batch_size = image_feats.shape[0]

        ptr = int(self.queue_ptr)
        assert self.queue_size % batch_size == 0  # for simplicity

        # replace the keys at ptr (dequeue and enqueue)
        self.image_queue[:, ptr:ptr + batch_size] = image_feats.T
        self.text_queue[:, ptr:ptr + batch_size] = text_feats.T
        self.idx_queue[:, ptr:ptr + batch_size] = idxs.T
        ptr = (ptr + batch_size) % self.queue_size  # move pointer

        self.queue_ptr[0] = ptr 
        

@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor)
        for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output        

