from remora.data_chunks import RemoraRead
from remora.inference import call_read_mods
from remora.model_util import load_model

read = RemoraRead.test_read()
model, model_metadata = load_model("remora_train_results/model_final.pt")
preds, labels, pos = call_read_mods(read, model, model_metadata)
