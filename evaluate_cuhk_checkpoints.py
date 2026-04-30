import argparse
import os
import random

import numpy as np
import torch
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import ruamel.yaml as yaml

from lib.config import cfg
#from lib.data import make_data_loader

#from lib.build_data.dataloader import get_dataloader
from lib.build_cuhk_data.dataloader import get_dataloader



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
        parser.add_argument('--config', default='./configs/Pretrain.yaml')
        parser.add_argument('--checkpoint', default='') 
        parser.add_argument('--resume', default=False, type=bool)
        parser.add_argument('--output_dir', default='Pretrain/')
        parser.add_argument('--text_encoder', default='bert-base-uncased')
        parser.add_argument('--device', default='cuda')
        parser.add_argument('--seed', default=42, type=int)
        parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')    
        parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
        parser.add_argument('--distributed', default=True, type=bool)
        self.parser = parser

        
from lib.engine.evaluate_tbpr_albef import evaluation,evaluate


def main():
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

    args = parser.parse_args(
        args = [
            "--config","configs/cuhkpedes/tbpr_albef.yaml"
        ]
    )

    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.ROOT = args.root
    cfg.freeze()

    opt = dataset_options()._par.parse_args(
        args=[]
    )
    
    opt.class_num = 11003
    opt.dataroot = './CUHK-PEDES/'
    model_path = r"./output/cuhkpedes\tbpr_albef/best-rstp-best.pth"

    opt.dataset = 'CUHK-PEDES'
    opt.wordtype = 'bert'
    opt.pkl_root = './bert-base-uncased/vocab.txt'  # same_id_new_
    
    opt.vocab_size = 5000
    
    opt.caption_length_max = 77

    opt.batch_size = cfg.SOLVER.IMS_PER_BATCH
    opt.mode = 'test'
    test_img_dataloader, test_txt_dataloader = get_dataloader(opt)
    opt.mode = 'train'


    albef_opt = albef_options().parser.parse_args(
        args=[
            "--config", r"./configs/Retrieval_flickr_tbpr_tower.yaml",
            "--output_dir", "output/Pretrain",
    #             "--checkpoint", r"F:\preTrainedModels\ALBEF.pth"
        ]
    )

    tokenizer = BertTokenizer.from_pretrained(albef_opt.text_encoder)
    albef_config = yaml.load(open(albef_opt.config, 'r'), Loader=yaml.Loader)
    albef_config['class_num'] = opt.class_num
    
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
    
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    
    semantic_list = [[i for i in tokenizer.encode(temp_list,add_special_tokens=False) if i != 100 ] for temp_list in semantic]
    


    print("Creating model")
    model = DSSAM(config=albef_config, text_encoder=albef_opt.text_encoder, tokenizer=tokenizer, semantic_list=semantic_list)

    checkpoint = torch.load(model_path, map_location='cpu') 
    state_dict = checkpoint['model']

    state_dict['image_queue'] = torch.randn_like(model.image_queue)
    state_dict['text_queue'] = torch.randn_like(model.text_queue)
    state_dict['idx_queue'] = model.idx_queue


    msg = model.load_state_dict(state_dict,strict=False)  
    device = torch.device(cfg.MODEL.DEVICE)
    model = model.eval().to(device)

    results_before,results_t2i,results_i2t = evaluation(model,test_img_dataloader,test_txt_dataloader,device,albef_config)

    print("Evaluation on {}".format(opt.dataset))
    print(results_t2i)


if __name__ == "__main__":
    main()

##print("")
