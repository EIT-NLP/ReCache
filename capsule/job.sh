#!/bin/bash

#SBATCH --job-name=config12        # 任务名字
#SBATCH --output=output_%j.txt        # 输出文件，%j会被任务号替换
#SBATCH --error=error_%j.txt          # 错误输出
#SBATCH --time=01:00:00             # 运行时间 (dd-hh:mm:ss)，任务运行完成后，会自动停止作业的，无关运行时间还有多少

#SBATCH --partition=dev_accelerated       # 分区名称: accelerated/accelerated-h100
#SBATCH --nodes=1                     # 节点数
#SBATCH --ntasks-per-node=1           # 每节点进程数
#SBATCH --gres=gpu:1                  # 每节点GPU卡数

#SBATCH --mail-type="NONE"             # Notify user by email when certain event types occur. Valid type values are NONE, BEGIN, END, FAIL, REQUEUE, ALL.

export WANDB_MODE=offline             # 任务结束之后把wandb日志下到本地，再传到自己的wandb账户中去

# 你的程序或者命令
bash train_config_12_lmu.sh