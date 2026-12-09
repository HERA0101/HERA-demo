import os
import json
# os.environ['CUDA_VISIBLE_DEVICES'] = '5'
os.environ['WANDB_MODE'] = 'disabled'
import yaml
import torch
import socket
import transformers
from datetime import datetime
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.logger import get_log
from utils.dev_parse import load_config, print_dict_paths
from utils.finetune_utils import get_data
from utils.evaluate_utils import  MATH_DATASETS, COMMONSENSE_DATASETS, evaluate_dataset
from utils.train_utils import set_global_seed, convert_target_modules, get_trainable_params_numbers, print_delta_time, convert_lora_params_dtype

from hera import (
    replace_hera_linear,
    merge_hera_model,
    collect_hera_effective_ranks,
    hera_effective_rank_score,
)


class EffectiveRankTrainer(transformers.Trainer):
    def __init__(
        self,
        *args,
        effective_rank_loss_weight=0.0,
        effective_rank_loss_warmup_steps=0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.effective_rank_loss_weight = float(effective_rank_loss_weight)
        self.effective_rank_loss_warmup_steps = max(0, int(effective_rank_loss_warmup_steps))

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        if isinstance(outputs, dict):
            loss = outputs["loss"]
        else:
            loss = outputs.loss

        if (
            self.effective_rank_loss_weight > 0
            and self.state.global_step >= self.effective_rank_loss_warmup_steps
        ):
            rank_score = hera_effective_rank_score(model)
            loss = loss - self.effective_rank_loss_weight * rank_score

        return (loss, outputs) if return_outputs else loss


class EffectiveRankCallback(transformers.TrainerCallback):
    def __init__(self, output_dir, logger, log_steps=100):
        self.output_dir = output_dir
        self.logger = logger
        self.log_steps = max(1, int(log_steps))
        self.jsonl_path = os.path.join(output_dir, "effective_rank_steps.jsonl")
        self.latest_path = os.path.join(output_dir, "effective_rank_latest.json")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 0 or state.global_step % self.log_steps != 0:
            return control
        if not state.is_world_process_zero:
            return control

        model = kwargs.get("model")
        if model is None:
            return control

        effective_rank_log = collect_hera_effective_ranks(model)
        effective_rank_log["step"] = int(state.global_step)
        os.makedirs(self.output_dir, exist_ok=True)
        with open(self.jsonl_path, "a") as file:
            file.write(json.dumps(effective_rank_log) + "\n")
        with open(self.latest_path, "w") as file:
            json.dump(effective_rank_log, file, indent=4)
        self.logger.info(
            f"HERA effective rank at step {state.global_step}: {effective_rank_log['summary']}"
        )
        return control


if __name__ == "__main__":
    config_dict, config = load_config("config/lora.yaml")
    logger = get_log(config.output_dir, "setting")
    with open(os.path.join(config.output_dir, "config.yaml"), "w") as file:
        yaml.dump(config_dict, file, default_flow_style=False, sort_keys=False)
    
    ## prepare
    server_name = socket.gethostname()
    logger.info(f"server_name: {server_name}")
    print_dict_paths(config_dict, logger)
    train_config = config.train_config
    test_config = config.test_config
    lora_config = config.lora_config
    lora_config.target_modules = convert_target_modules(lora_config.target_modules)
    set_global_seed(config.seed)
    ft_start_time = datetime.now()
    
    ## model
    model = AutoModelForCausalLM.from_pretrained(config.model, torch_dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(config.model)
    tokenizer.pad_token_id = (0)  # unk. we want this to be different from the eos token
    tokenizer.padding_side = "left"  # allow batched inference
    
    ## lora
    peft_config = LoraConfig(
        r=lora_config.rank,
        lora_alpha=lora_config.lora_alpha,
        target_modules=lora_config.target_modules,
        lora_dropout=lora_config.lora_dropout,
        use_dora=getattr(lora_config, "use_dora", False),
    )
    model = get_peft_model(model, peft_config, autocast_adapter_dtype=False)
    
    ## HERA
    if getattr(lora_config, "use_hera", False):
        replace_hera_linear(
            model,
            use_hera_checkpoint=getattr(lora_config, "use_hera_checkpoint", False),
            use_hera_detach_input=getattr(lora_config, "use_hera_detach_input", False),
            use_hera_inplace_add=getattr(lora_config, "use_hera_inplace_add", True),
            use_mixed_cayley=getattr(lora_config, "use_mixed_cayley", False),
            mixed_cayley_interval=getattr(lora_config, "mixed_cayley_interval", 4),
        )

    convert_lora_params_dtype(model, dtype=lora_config.dtype)
    logger.info(model)
    rate = get_trainable_params_numbers(model, path=os.path.join(config.output_dir, "num_params.json"))
    logger.info(rate)

    ## print trainable names
    logger.info("### Trainable Parameters:")
    for name, parameter in model.named_parameters():
        if parameter.requires_grad is True:
            logger.info(f"{name}: {parameter.dtype}")

    ## finetune
    if config.finetune:
        train_data, val_data = get_data(
            config.data_path, 
            train_config.val_set_size, 
            tokenizer, 
            train_config.max_length, 
            train_config.train_on_inputs
            )
        training_args = transformers.TrainingArguments(
            warmup_steps=100,
            save_only_model=True,
            per_device_train_batch_size=train_config.micro_batch_size,
            gradient_accumulation_steps=train_config.batch_size//train_config.micro_batch_size,
            gradient_checkpointing=train_config.use_gradient_checkpointing,
            num_train_epochs=train_config.num_epochs,
            learning_rate=train_config.lr,
            weight_decay=train_config.weight_decay,
            bf16=True,
            logging_steps=10,
            eval_strategy="steps" if train_config.val_set_size > 0 else "no",
            save_strategy="steps",
            eval_steps=train_config.eval_step if train_config.val_set_size > 0 else None,
            save_steps=train_config.save_step,
            output_dir=os.path.join(config.output_dir, "finetuned_result"),
            save_total_limit=1,
            load_best_model_at_end=True if train_config.val_set_size > 0 else False,
            report_to=None,
            seed=config.seed,
            )
        callbacks = []
        if getattr(lora_config, "use_hera", False):
            callbacks.append(EffectiveRankCallback(
                output_dir=config.output_dir,
                logger=logger,
                log_steps=getattr(train_config, "effective_rank_log_steps", 100),
            ))

        effective_rank_loss_weight = 0.0
        effective_rank_loss_warmup_steps = 0
        if getattr(lora_config, "use_hera", False):
            effective_rank_loss_weight = getattr(train_config, "effective_rank_loss_weight", 0.0)
            effective_rank_loss_warmup_steps = getattr(train_config, "effective_rank_loss_warmup_steps", 0)
            logger.info(f"HERA effective rank loss weight: {effective_rank_loss_weight}")
            logger.info(f"HERA effective rank loss warmup steps: {effective_rank_loss_warmup_steps}")

        trainer = EffectiveRankTrainer(
            model=model,
            train_dataset=train_data,
            eval_dataset=val_data,
            args=training_args,
            data_collator=transformers.DataCollatorForSeq2Seq(
                tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
            ),
            callbacks=callbacks,
            effective_rank_loss_weight=effective_rank_loss_weight,
            effective_rank_loss_warmup_steps=effective_rank_loss_warmup_steps,
        )
        trainer.train()
        model.save_pretrained(os.path.join(config.output_dir, "finetuned_result"))
        print_delta_time(ft_start_time, logger)

    ## evaluate
    if config.evaluate:
        model.eval()
        if test_config.merge:
            if getattr(lora_config, "use_hera", False):
                logger.info("Merging HERA weights into base linear layers for evaluation.")
                model = merge_hera_model(
                    model,
                    block_size=getattr(test_config, "merge_block_size", 1024),
                )
            else:
                model = model.merge_and_unload()
        torch.cuda.empty_cache()
        
        test_datasets = MATH_DATASETS if "math" in config.data_path else COMMONSENSE_DATASETS
        if test_config.test_dataset_ids != "":
            test_datasets = [test_datasets[int(i)] for i in test_config.test_dataset_ids]
        
        set_global_seed(config.seed)
        eval_start_time = datetime.now()
        for test_dataset in test_datasets:
            accuracy = evaluate_dataset(model, tokenizer, test_dataset, test_config.test_batch_size, os.path.join(config.output_dir, "evaluated_result"))
            if accuracy < 0.01:
                logger.info("stop evaluate due to poor accuracy.")
                break
        print_delta_time(eval_start_time, logger)
