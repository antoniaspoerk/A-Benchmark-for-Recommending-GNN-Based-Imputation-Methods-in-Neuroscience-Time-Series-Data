import numpy as np
from imputegap.recovery.contamination import GenGAP
from imputegap.wrapper.AlgoPython.PoGeVon.recovPoGeVon import recovPoGeVon

T, N = 300, 10
data = np.arange(1, T * N + 1, dtype=float).reshape(T, N)    # row 1: 1-10, row 2: 11-20, row 3: 21-30
incomp = GenGAP.mcar(data)  #contaminate data

recov = recovPoGeVon(incomp, seq_len=24, batch_size=8, epochs=1, batches_epoch=2, verbose=False)

missing = np.isnan(incomp)
print("shape:", recov.shape, " NaN left:", np.isnan(recov).sum())
print("known values unchanged:", np.array_equal(recov[~missing], data[~missing]))
print("missing values:", missing.sum())
print("columns with gaps:", np.where(missing.any(axis=0))[0])
np.set_printoptions(precision=2, suppress=True)
print(recov)
print(recov[missing])