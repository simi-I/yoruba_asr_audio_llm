import argparse
import yaml
import torch
from transformers import (
    Qwen2AudioForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model
from src.dataset import AudioDataset
from src.collator import AudioDataCollator

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_asr.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}                                
    dtype = dtype_map[cfg["dtype"]]

    model = Qwen2AudioForConditionalGeneration.from_pretrained(                                                                 
          cfg["model_id"], torch_dtype=dtype, trust_remote_code=True
      ).to("cuda") 
    
    processor = AutoProcessor.from_pretrained(
          cfg["model_id"], trust_remote_code=True, sampling_rate=16000                                                            
      )                                                                                                                           
   
    train_dataset = AudioDataset(cfg["data"]["train_json"])                                                                     
    eval_dataset  = AudioDataset(cfg["data"]["eval_json"])                                                                    
    print(f"Train: {len(train_dataset)}  |  Eval: {len(eval_dataset)}")
                                                                                                                                
    data_collator = AudioDataCollator(  
        processor=processor,                                                                                                    
        task_prompt=cfg["data"]["task_prompt"],                                                                                 
    )                                       
                                                                                                                                
    lc = cfg["lora"]                                                                                                          
    lora_config = LoraConfig(                                                                                                   
        r=lc["r"],
        lora_alpha=lc["lora_alpha"],                                                                                            
        lora_dropout=lc["lora_dropout"],                                                                                      
        use_rslora=lc["use_rslora"],
        bias=lc["bias"],                                                                                                        
        task_type=lc["task_type"],      
        target_modules=lc["target_modules"],                                                                                    
    )                                                                                                                           
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()                                                                                          
                                                                                                                            
    t = cfg["training"]
    lr       = t["learning_rate"]                                                                                               
    epochs   = t["epochs"]                  
    schedule = t["lr_scheduler_type"]                                                                                           
    run_name = f"yorllm-audio-{lr}_lr-{epochs}_epochs-{schedule}"                                                             
                                                                                                                                
    training_args = TrainingArguments(      
        output_dir=t["output_dir"],                                                                                             
        num_train_epochs=epochs,                                                                                                
        per_device_train_batch_size=t["batch_size"],                                                                            
        per_device_eval_batch_size=t["batch_size"],                                                                             
        gradient_accumulation_steps=t["gradient_accumulation_steps"],                                                           
        learning_rate=lr,                                                                                                     
        weight_decay=t["weight_decay"],
        eval_strategy="steps",                                                                                                  
        eval_steps=t["eval_steps"],         
        save_strategy="steps",                                                                                                  
        save_steps=t["save_steps"],                                                                                           
        lr_scheduler_type=schedule,                                                                                             
        bf16=t["bf16"],
        remove_unused_columns=False,                                                                                            
        run_name=run_name,                                                                                                    
        logging_dir=f"outputs/logs/{run_name}",
        gradient_checkpointing=t["gradient_checkpointing"],                                                                     
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )                                                                                                                           
                                                                                                                                
    trainer = Trainer(                      
        model=model,                                                                                                            
        args=training_args,                                                                                                   
        train_dataset=train_dataset,                                                                                            
        eval_dataset=eval_dataset,
        data_collator=data_collator,                                                                                            
    )                                                                                                                         

    trainer.train()                         
                                        

if __name__ == "__main__":                                                                                                      
    main()
