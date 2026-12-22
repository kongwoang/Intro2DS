import lmdb
import os

def create_smoke_subset(src_lmdb_path, dest_lmdb_path, num_samples=480):
    os.makedirs(os.path.dirname(dest_lmdb_path), exist_ok=True)
    
    src_env = lmdb.open(src_lmdb_path, subdir=False, readonly=True, lock=False, readahead=False, meminit=False)
    dest_env = lmdb.open(dest_lmdb_path, subdir=False, map_size=104857600)
    
    with src_env.begin(write=False) as src_txn, dest_env.begin(write=True) as dest_txn:
        cursor = src_txn.cursor()
        count = 0
        
        for key, value in cursor:
            if count >= num_samples:
                break
            
            dest_txn.put(key, value)
            count += 1
            
    src_env.close()
    dest_env.close()
    
    print(f"Completely extract {count} samples from {src_lmdb_path}")
    print(f"Subset saved at: {dest_lmdb_path}")

if __name__ == "__main__":
    SOURCE_PATH = "./data/train_no_test_af/train.lmdb"
    DEST_PATH = "./data/train_smoke/train.lmdb"
    
    print("Start creating Smoke Train data...")
    create_smoke_subset(SOURCE_PATH, DEST_PATH, num_samples=480)