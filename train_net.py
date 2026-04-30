import argparse
import os
import random

import collections

import numpy as np
import torch
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import ruamel.yaml as yaml
import time

from lib.config import cfg
#from lib.data import make_data_loader

#from lib.build_data.dataloader import get_dataloader
from lib.build_cuhk_data.dataloader import get_dataloader

from transformers import BertTokenizer

from lib.engine.train_albef_tbpr import do_train
# from lib.models.model import build_model
#from lib.models.mmtbpr_cliora_model import build_mmtbpr_cliora_model
from lib.solver import make_lr_scheduler, make_optimizer
from lib.utils.checkpoint import Checkpointer
from lib.utils.comm import get_rank, synchronize
from lib.utils.directory import makedir
from lib.utils.logger import setup_logger
from lib.utils.metric_logger import MetricLogger, TensorboardLogger

from lib.albef.model_tbpr_tower_retrieval_reduce_share_newalign import DSSAM
from lib.albef.tbpr_vit import resize_pos_embed
from lib.albef.tokenization_bert import BertTokenizer

import utils


def set_random_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    

class dataset_options():
    def __init__(self):
        self._par = argparse.ArgumentParser(description='options for Deep Cross Modal')
        self._par.add_argument('--dataset', type=str)
        self._par.add_argument('--wordtype', type=str)
        self._par.add_argument('--pkl_root', type=str)
        self._par.add_argument('--class_num', type=int)
        self._par.add_argument('--vocab_size', type=int)
        self._par.add_argument('--dataroot', type=str)
        self._par.add_argument('--mode', type=str)
        self._par.add_argument('--batch_size', type=int)
        self._par.add_argument('--caption_length_max', type=int)


class albef_options():
    def __init__(self):
        parser = argparse.ArgumentParser()
        parser.add_argument('--config', default='./configs/tbpr_model.yaml')
        parser.add_argument('--checkpoint', default='') 
        parser.add_argument('--resume', default=False, type=bool)
        parser.add_argument('--output_dir', default='Pretrain/')
        parser.add_argument('--text_encoder', default='../human-parsing/bert-base-uncased/')
        parser.add_argument('--device', default='cuda')
        parser.add_argument('--seed', default=42, type=int)
        parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')    
        parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
        parser.add_argument('--distributed', default=True, type=bool)
        self.parser = parser
        # args = parser.parse_args(
        #     args=[
        #         "--config", r"./configs/Retrieval_flickr_tbpr.yaml",
        #         "--output_dir", "output/Pretrain",
        #         "--checkpoint", r"F:\preTrainedModels\ALBEF_4M.pth"
        #     ]
        # )

def train(cfg,logger, output_dir, local_rank, distributed, resume_from, use_tensorboard,dataset):
    opt = dataset_options()._par.parse_args(
        args=[]
    )
    #############################################
    # set datasets and path
    opt.dataset = dataset
    opt.wordtype = 'bert'
    opt.pkl_root = '../human-parsing/bert-base-uncased/'  # same_id_new_
    opt.class_num = 11003
    opt.vocab_size = 5000
    # dataset path
    opt.dataroot = os.path.join('../sam-for-tbpr/',dataset)
    opt.caption_length_max = 77

    opt.mode = "train"
    opt.batch_size = cfg.SOLVER.IMS_PER_BATCH
    train_dataloader = get_dataloader(opt)
    opt.mode = 'test'
    test_img_dataloader, test_txt_dataloader = get_dataloader(opt)
    opt.mode = 'train'

    albef_opt = albef_options().parser.parse_args(
        args=[
            "--config", r"./configs/Retrieval_flickr_tbpr_tower.yaml",
            "--output_dir", "output/Pretrain",
            "--checkpoint", r"./ALBEF.pth"
        ]
    )

    tokenizer = BertTokenizer.from_pretrained(albef_opt.text_encoder)
    albef_config = yaml.load(open(albef_opt.config, 'r'), Loader=yaml.Loader)
    albef_config['itm_weight'] = 30.0
    albef_config['score_weight'] = 10.0
    albef_config['ita_weight'] = 1.0
    albef_config['align_weight'] = 0.2
    albef_config['mask_num'] = 4
    albef_config['token_length'] = 16
    albef_config['sim_weight_t'] = 0.6
    albef_config['mlm_prob'] = 0.10

    #hair_list = ["hair","blonde","curl","wigs","Braid","Bob","bun","Updo","Beehive","Afro","thick"]
    hair_list = ["hair","blonde","curl","wigs","braid","bob","bun","updo","beehive","afro","thick","haired","pony","ponytail","bald","wig"]
    #wear_list = ["sweater","shirt","coat","tops","jackets","suit","dress","clothing","uniform","tails","topcoat","poncho","blouse","vest","polo","blouse","tanktop","waistcoat"]
    wear_list = [
        "sweater","shirt","coat","tops","jackets","suit","dress","clothing","uniform","tails","topcoat",
        "poncho","blouse","vest","polo","blouse","tanktop","waistcoat","sweatshirt","jacket","hoodie","top",
        "tshirt","hoody","breaker","clothes","sleeves","gown","shawl","overcoat","sundress","jumper","outfit",
        "armor","tuxedo","kimono","robe","shirts","costume","bikini","jumpsuit","jilbab","swimsuit"
    ]
    #down_list = ["trousers","jeans","braces","fours","knickers","braces","belt","skirt","breeches"]
    down_list = ["trousers","jeans","braces","fours","knickers","braces","belt","skirt","breeches",\
                 "pants","slacks","shorts","pant","jean","leggings","short","miniskirt","tight","tights",
                 "pajamas","trunks"]
    #shoe_list = ["shoe","heel","moccasin","boot","slippers","sandal","clog","pumps"]
    shoe_list = ["shoe","heel","moccasin","boot","slippers","sandal","clog","pumps","shoes","sneakers","sandals",\
                 "flops","boots","sandels","heels","sandles","loafers","flats"]

    bag_list = ["backpack","bag","bags","knapsack","purse","briefcase","handbag","case","suitcase"]
    glasses_list = ["glasses","glass","sunglass","sunglasses"]
    
    semantic = [
        hair_list,
        wear_list,
        down_list,
        shoe_list,
        bag_list,
        glasses_list
    ]
    
    tokenizer = BertTokenizer.from_pretrained(opt.pkl_root)
    
    semantic_list = [[i for i in tokenizer.encode(temp_list,add_special_tokens=False) if i != 100 ] for temp_list in semantic]

    utils.init_distributed_mode(albef_opt)

    #### Model #### 
    print("Creating model")
    model = DSSAM(config=albef_config, text_encoder=albef_opt.text_encoder, tokenizer=tokenizer, semantic_list=semantic_list)
    
    if albef_opt.checkpoint:    
        checkpoint = torch.load(albef_opt.checkpoint, map_location='cpu') 
        state_dict = checkpoint['model']
        
        dic = collections.OrderedDict()
        
        # reshape positional embedding to accomodate for image resolution change
        pos_embed_reshaped = resize_pos_embed(state_dict['visual_encoder.pos_embed'],albef_config['image_res_width']//16,albef_config['image_res_height']//16)
        #interpolate_pos_embed(state_dict['visual_encoder.pos_embed'],model.visual_encoder)         
        state_dict['visual_encoder.pos_embed'] = pos_embed_reshaped
        m_pos_embed_reshaped = resize_pos_embed(state_dict['visual_encoder_m.pos_embed'],albef_config['image_res_width']//16,albef_config['image_res_height']//16)
        #interpolate_pos_embed(state_dict['visual_encoder_m.pos_embed'],model.visual_encoder_m)   
        state_dict['visual_encoder_m.pos_embed'] = m_pos_embed_reshaped 
        # state_dict['image_queue'] = state_dict['image_queue'][:,0:512]
        # state_dict['text_queue'] = state_dict['text_queue'][:,0:512]
        #state_dict['idx_queue'] = state_dict['idx_queue'][:,0:512]
        for i in state_dict.keys():
            if "text_encoder.cls" in i:
                dic[i[len("text_encoder.cls."):]] = state_dict[i]
                #print(i)
        
        for key in list(state_dict.keys()):
            if 'bert' in key:
                encoder_key = key.replace('bert.','')         
                state_dict[encoder_key] = state_dict[key] 
                del state_dict[key]   
                
        msg = model.load_state_dict(state_dict,strict=False)  
        msg_mlm = model.mlm_head.load_state_dict(dic)
        
        print('load checkpoint from %s'%albef_opt.checkpoint)
        print(msg)  
        print(msg_mlm)

    #model = build_mmtbpr_cliora_model(cfg)
    device = torch.device(cfg.MODEL.DEVICE)

    queue_size = 65536
    fast_eval_epoch = 20
    # model.image_queue = model.image_queue[:,:queue_size]
    # model.text_queue = model.text_queue[:,:queue_size]
    # model.idx_queue = model.idx_queue[:,:queue_size]
    # model.queue_ptr = torch.zeros(1, dtype=torch.long)
    # model.queue_size = queue_size

    model = model.to(device)

    #logger.info(model)
    logger.info(opt)
    logger.info(albef_opt)
    logger.info(albef_config)
    logger.info("Queue Size : {}".format(queue_size))
    logger.info("Model_size: {:.5f}M".format(sum(p.numel() for p in model.parameters()) / 1000000.0))

    optimizer = make_optimizer(cfg, model)
    scheduler = make_lr_scheduler(cfg, optimizer)

    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            # this should be removed if we update BatchNorm stats
            broadcast_buffers=False,
        )

    arguments = {}
    arguments["iteration"] = 0
    arguments["epoch"] = 0

    save_to_disk = get_rank() == 0
    checkpointer = Checkpointer(model, optimizer, scheduler, output_dir, save_to_disk)
    if cfg.MODEL.WEIGHT != "imagenet":
        if os.path.isfile(cfg.MODEL.WEIGHT):
            checkpointer.load(cfg.MODEL.WEIGHT)
        else:
            raise IOError("{} is not a checkpoint file".format(cfg.MODEL.WEIGHT))
    if resume_from:
        if os.path.isfile(resume_from):
            extra_checkpoint_data = checkpointer.resume(resume_from)
            arguments.update(extra_checkpoint_data)
        else:
            raise IOError("{} is not a checkpoint file".format(resume_from))

    if use_tensorboard:
        #print(output_dir)
        #print(os.path.join(output_dir, "tensorboard"))
        meters = TensorboardLogger(
            log_dir=os.path.join(output_dir, "tensorboard"),
            start_iter=arguments["iteration"],
            delimiter="  ",
        )
    else:
        meters = MetricLogger(delimiter="  ")

    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    evaluate_period = cfg.SOLVER.EVALUATE_PERIOD
    arguments["max_epoch"] = cfg.SOLVER.NUM_EPOCHS
    arguments["distributed"] = distributed

    do_train(
        model,
        train_dataloader,
        (test_img_dataloader,test_txt_dataloader),
        optimizer,
        scheduler,
        checkpointer,
        meters,
        device,
        checkpoint_period,
        evaluate_period,
        arguments,
        albef_config,
        fast_eval_epoch
    )

# CUDA_VISIBLE_DEVICES=0 python train_net.py --config configs/cuhkpedes/tbpr_albef.yaml
def main():
    set_random_seed()

    parser = argparse.ArgumentParser(description="PyTorch Person Search Training")
    parser.add_argument(
        "--root",
        default="./",
        help="root path",
        type=str,
    )
    parser.add_argument(
        "--config-file",
        default="",
        metavar="FILE",
        help="path to config file",
        type=str,
    )
    parser.add_argument(
        "--resume-from",
        help="the checkpoint file to resume from",
        type=str,
    )
    parser.add_argument(
        "--dataset",
        help="Dataset used in training",
        type=str,
        default="CUHK-PEDES"
    )
    parser.add_argument(
        "--local_rank",
        default=0,
        type=int,
    )
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--use-tensorboard",
        dest="use_tensorboard",
        help="Use tensorboardX logger (Requires tensorboardX and tensorflow installed)",
        action="store_true",
        default=False,
    )

    args = parser.parse_args()

    num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    args.distributed = num_gpus > 1

    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        synchronize()

    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.ROOT = args.root
    cfg.freeze()

    now = int(time.time())
    timeArray = time.localtime(now)
    otherStyleTime = time.strftime("%Y%m%d%H%M%S", timeArray)

    output_dir = os.path.join(
        args.root, "output", args.dataset,"training"+str(otherStyleTime)
    )
    print(args.config_file.split("/")[-2:])
    print(output_dir)
    makedir(output_dir)

    logger = setup_logger("PersonSearch", output_dir, get_rank())
    logger.info("Using {} GPUs".format(num_gpus))
    logger.info(args)

    logger.info("Loaded configuration file {}".format(args.config_file))
    with open(args.config_file, "r") as cf:
        config_str = "\n" + cf.read()
        logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    train(
        cfg,
        logger,
        output_dir,
        args.local_rank,
        args.distributed,
        args.resume_from,
        args.use_tensorboard,
        args.dataset
    )


if __name__ == "__main__":
    main()
