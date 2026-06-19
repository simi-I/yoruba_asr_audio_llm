# Data

Audio data is not tracked in this repository.

## Dataset

This project uses the Yoruba speech dataset from the AfricanVoices corpus.  
Visit the official download page to access the dataset: https://africanvoices.io/download

## Downloading the Dataset

### Option 1 — Web browser

Go to https://africanvoices.io/download and download the Yoruba split archives for `train`, `dev`, and `dev-test`.

### Option 2 — Terminal

You can use the following URLs to download each split directly. If they no longer work, visit https://africanvoices.io/download to get the updated URLs.                                                                                              
- **Train:** `https://dsnvoiceaisa.blob.ng2.stack01.mdx-i.com/dsnvoiceaisa/exports2/yoruba/train/Batch_${i}.tar.zst`            
- **Dev-Test:** `https://dsnvoiceaisa.blob.ng2.stack01.mdx-i.com/dsnvoiceaisa/exports2/yoruba/dev-test/Batch_${i}.tar.zst`
- **Test:** `https://dsnvoiceaisa.blob.ng2.stack01.mdx-i.com/dsnvoiceaisa/exports2/yoruba/test/Batch_${i}.tar.zst` 




**Train:**
```bash
mkdir -p archives/train && cd archives/train
for i in $(seq 1 N); do
  wget -c "<train-batch-url>/Batch_${i}.tar.zst"
done
```

**Dev:**
```bash
mkdir -p archives/dev && cd archives/dev
for i in $(seq 1 N); do
  wget -c "<dev-batch-url>/Batch_${i}.tar.zst"
done
```

**Dev-Test:**
```bash
mkdir -p archives/test && cd archives/test
for i in $(seq 1 N); do
  wget -c "<test-batch-url>/Batch_${i}.tar.zst"
done
```

> Replace `N` with the number of batches for each split and the URLs with those found on the download page.

Ensure your downloaded archives are organised as follows before preprocessing:

```
archives/
├── train/
│   ├── Batch_1.tar.zst
│   └── Batch_2.tar.zst
├── dev/
│   └── Batch_1.tar.zst
└── test/
    └── Batch_1.tar.zst
```

## Preprocessing

Once downloaded, run the preprocessing script to extract all archives and generate the JSON splits:

```bash
python scripts/preprocess.py \
    --archive_dir archives \
    --batch_dir data/naija_audio
```

This will:
1. Extract every `.tar.zst` file found in each of the `train/`, `dev/`, and `test/` folders
2. Build JSON records from the metadata of each batch
3. Save the splits to `data/splits/`

## Output

```
data/splits/
├── naija_train.json
├── naija_dev.json
└── naija_test.json
```

Each record has the following format:

```json
{
  "id": "pcm_m_PECT1M144_ev_spontaneous_164",
  "path": "/absolute/path/to/audio.flac",
  "name": "transcript text here"
}
```

> **Note:** The JSON files contain absolute paths tied to your machine. Do not copy them between servers — always regenerate by rerunning `preprocess.py`.
