"""QTI: DIPY's linear + planar tensor-encoding dataset (qte_lte_pte, downloaded on first use)."""
import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.data import get_fnames
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.qti import QtiModel

METRICS = ("md", "fa", "ufa", "c_md", "c_c", "mk")


def load_gradients():
    _, fbval, fbvec, _ = get_fnames(name="qte_lte_pte")
    bvals, bvecs = read_bvals_bvecs(str(fbval), str(fbvec))
    shape = np.array(["LTE"] * 61 + ["PTE"] * 61)
    gtab = gradient_table(bvals, bvecs=bvecs, btens=shape)
    # the b = 0 image of the planar block is 16-21 % darker than expected from its own data: left out, as in the paper
    keep = ~((bvals < 50) & (shape == "PTE"))
    return gradient_table(bvals[keep], bvecs=gtab.bvecs[keep], btens=gtab.btens[keep], b0_threshold=50), keep


def load_slice(z=33):
    fdata, _, _, fmask = get_fnames(name="qte_lte_pte")
    _, keep = load_gradients()
    data = np.asarray(nib.load(fdata).dataobj[:, :, z], dtype=np.float32)[..., keep]
    return data, np.asarray(nib.load(fmask).dataobj)[:, :, z] > 0


def qti_metrics(gtab, signals, method="WLS", **kwargs):
    """Metrics that DIPY's QTI reports for these signals."""
    with np.errstate(all="ignore"):
        fit = QtiModel(gtab, fit_method=method, **kwargs).fit(np.asarray(signals, dtype=np.float64))
        return {m: np.asarray(getattr(fit, m), dtype=np.float64) for m in METRICS}
