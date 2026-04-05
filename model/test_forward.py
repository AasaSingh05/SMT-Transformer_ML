import torch
from pretrain import pretrain
from train import train
import time

def test():
    print("="*50)
    print("Testing Pretraining Pipeline")
    print("="*50)
    start = time.time()
    try:
        pretrain()
        print(f"Pretraining test PASSED in {time.time()-start:.2f}s")
    except Exception as e:
        print(f"Pretraining test FAILED: {e}")
        raise e
        
    print("\n" + "="*50)
    print("Testing Fine-tuning Pipeline")
    print("="*50)
    start = time.time()
    try:
        train()
        print(f"Fine-tuning test PASSED in {time.time()-start:.2f}s")
    except Exception as e:
        print(f"Fine-tuning test FAILED: {e}")
        raise e

if __name__ == "__main__":
    test()
