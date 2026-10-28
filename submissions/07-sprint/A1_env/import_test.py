import ultrafast
import ultrafast.train, ultrafast.callbacks, ultrafast.datamodules
import ultrafast.featurizers, ultrafast.model, ultrafast.utils
import torch
print("ultrafast:", ultrafast.__file__)
print("torch.__version__:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("torch.cuda.is_available():", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
import pytorch_lightning, lightning, sklearn, rdkit, numpy, pandas
print("pytorch_lightning:", pytorch_lightning.__version__)
print("lightning:", lightning.__version__)
print("sklearn:", sklearn.__version__, "| rdkit:", rdkit.__version__)
print("numpy:", numpy.__version__, "| pandas:", pandas.__version__)
