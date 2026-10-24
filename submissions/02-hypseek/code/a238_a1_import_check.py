import sys, torch, unicore
import unimol.models.three_hybrid_model
import unimol.tasks.test_task
assert sys.version_info[:3] == (3, 11, 8)
assert torch.__version__ == '2.7.0+cu118'
assert torch.cuda.is_available()
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__)
print('Torch CUDA:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
print('HypSeek/Uni-Core imports: PASS')
