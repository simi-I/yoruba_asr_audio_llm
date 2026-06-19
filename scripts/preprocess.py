import argparse                                                                                                                 
import json                                                                                                                     
import os                                                                                                                       
import tarfile                                                                                                                  
                                                                                                                                
import zstandard as zstd                                                                                                        
import pandas as pd                                                                                                             
                                                                                                                                
                                                                                                                                
SPLITS = ["train", "dev", "test"]                                                                                               
                                                                                                                                
                                                                                                                            
def extract_tar_zst(archive_path: str, extract_to: str):
    os.makedirs(extract_to, exist_ok=True)
    with open(archive_path, "rb") as compressed:                                                                                
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(compressed) as decompressed:                                                                    
            with tarfile.open(fileobj=decompressed, mode="r|") as tar:                                                        
                tar.extractall(path=extract_to, filter="data")
    print(f"Extracted {os.path.basename(archive_path)} -> {extract_to}")                                                        
                                        
                                                                                                                                
def extract_split(archive_dir: str, batch_dir: str, split: str) -> list:                                                        
    split_archive_dir = os.path.join(archive_dir, split)                                                                        
    archives = sorted(f for f in os.listdir(split_archive_dir) if f.endswith(".tar.zst"))                                       
    if not archives:                                                                                                          
        raise FileNotFoundError(f"No .tar.zst files found in {split_archive_dir}")                                              
                                                                                                                                
    batch_names = []                                                                                                            
    for archive in archives:                                                                                                    
        batch_name = archive.replace(".tar.zst", "")                                                                            
        extract_tar_zst(                                                                                                        
            os.path.join(split_archive_dir, archive),
            os.path.join(batch_dir, split, batch_name),                                                                         
        )                                                                                                                     
        batch_names.append(batch_name)
                                                                                                                                
    return batch_names
                                                                                                                                
                                                                                                                            
def build_records(batch_dir: str, split: str, batch_names: list) -> list:
    records = []
                                                                                                                                
    for batch_name in batch_names:
        batch_root = os.path.join(batch_dir, split, batch_name)                                                                 
        meta_path = os.path.join(batch_root, "metadata.csv")                                                                  
                                        
        df = pd.read_excel(meta_path, engine="openpyxl")
                                                                                                                                
        for _, row in df.iterrows():
            transcript = str(row["transcript"]).strip()                                                                         
            if not transcript or transcript.lower() == "nan":                                                                 
                continue                                                                                                        
                                                                                                                            
            full_audio_path = os.path.join(batch_root, str(row["audio_path"]).strip())
            if not os.path.exists(full_audio_path):
                print(f"Missing: {full_audio_path}")
                continue                                                                                                        

            records.append({                                                                                                    
                "id":   str(row["audio_id"]).strip(),                                                                         
                "path": full_audio_path,
                "name": transcript,                                                                                             
            })
                                                                                                                                
    return records                                                                                                            


def main():
    parser = argparse.ArgumentParser(description="Preprocess NaijaSpeech audio for ASR fine-tuning")
    parser.add_argument("--archive_dir", required=True, help="Folder containing train/dev/test subdirectories with .tar.zst files")                                     
    parser.add_argument("--batch_dir",   required=True, help="Root dir to extract audio into (e.g. data/naija_audio)")
    parser.add_argument("--output_dir",  default="data/splits")                                                                 
    args = parser.parse_args()                                                                                                  
                                                                                                                                
    os.makedirs(args.output_dir, exist_ok=True)                                                                                 
                                                                                                                            
    for split in SPLITS:                                                                                                        
        print(f"\n--- Processing {split} ---")                                                                                  
        batch_names = extract_split(args.archive_dir, args.batch_dir, split)
        records = build_records(args.batch_dir, split, batch_names)                                                             
        print(f"{split}: {len(records)} examples")                                                                            
                                            
        out_path = os.path.join(args.output_dir, f"naija_{split}.json")                                                         
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)                                                                 
        print(f"Saved -> {out_path}")                                                                                         
                                                                                                                                
                                                                                                                                
if __name__ == "__main__":
    main()