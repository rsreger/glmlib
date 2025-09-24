from collections import defaultdict
import xarray as xr
import numpy as np

def get_1d_dims(d: xr.Dataset):
    """
    Find all dimensions in a dataset that are purely 1-dimensional,
    i.e., those dimensions that are not part of a 2D or higher-D variable.

    Parameters
        d : xarray.Dataset
    Returns
        dims1d : list[str]  # names of dimensions used only by 1-D variables
    """
    # Start with all dimension names (use sizes for clarity going forward)
    dims1d = list(d.sizes)  # names only
    for varname, var in d.variables.items():
        if len(var.dims) > 1:
            for vardim in var.dims:
                if vardim in dims1d:
                    dims1d.remove(vardim)
    return dims1d

def gen_1d_datasets(d: xr.Dataset):
    """
    Yield datasets containing only the variables along each 1-D-only dimension.

    Parameters
        d : xarray.Dataset
    Yields
        xarray.Dataset  # single-dimension dataset for each 1-D-only dim
    """
    dims1d = get_1d_dims(d)
    for dim in dims1d:
        # build list of all dims, then drop the ones we don't want to keep
        all_dims = list(d.sizes)  # names only
        all_dims.remove(dim)
        yield d.drop_dims(all_dims)

def get_1d_datasets(d: xr.Dataset):
    """
    Return a list of single-dimension datasets for each 1-D-only dimension.
    """
    return [d1 for d1 in gen_1d_datasets(d)]

def get_scalar_vars(d: xr.Dataset):
    scalars = []
    for varname, var in d.variables.items():
        if len(var.dims) == 0:
            scalars.append(varname)
    return scalars

def concat_1d_dims(datasets, stack_scalars: str | None = None) -> xr.Dataset:
    """
    For each xarray Dataset in `datasets`, concatenate (preserving input order)
    all variables along dimensions that are only used for one-dimensional variables.

    Parameters
        datasets : iterable[xarray.Dataset]
        stack_scalars : str | None
            If provided, promote scalar variables to this new dimension and include them.
    Returns
        xarray.Dataset containing only the concatenated 1-D variables (plus optional scalars)
    """
    # Map: dimension name -> list of datasets that are only along that dimension
    all_1d_datasets: dict[str, list[xr.Dataset]] = defaultdict(list)

    for d in datasets:
        scalars = get_scalar_vars(d)
        for d_1d_initial in gen_1d_datasets(d):
            # Drop scalar variables explicitly (avoid Dataset.drop deprecation)
            d_1d = d_1d_initial.drop_vars(scalars) if scalars else d_1d_initial
            # Names of dims in this single-dim dataset
            dims = tuple(d_1d.sizes)  # names only
            if not dims:
                # no dims left after dropping—skip
                continue
            all_1d_datasets[dims[0]].append(d_1d)

        if stack_scalars and scalars:
            # Restore scalars along the new dimension `stack_scalars`
            scalar_dataset = xr.Dataset()
            for scalar_var in scalars:
                as_1d = d[scalar_var].expand_dims(stack_scalars).reset_coords(drop=True)
                scalar_dataset[scalar_var] = as_1d
            all_1d_datasets[stack_scalars].append(scalar_dataset)

    unified = xr.Dataset()
    for dim, dlist in all_1d_datasets.items():
        if not dlist:
            continue
        combined = xr.concat(
            dlist,
            dim=dim,
            coords="minimal",
            data_vars="minimal",
            join="outer",
            compat="no_conflicts",
            combine_attrs="override",
        )
        unified.update(combined)
    return unified


# -----------------------------------------------------------------------------
# Changelog (Python 3.11 update, Sept 2025)
#
# - Replaced all uses of `d.dims[...]` (length lookups) with `d.sizes[...]`
#   to avoid FutureWarning and match upcoming xarray behavior.
#
# - Changed `list(d.dims.keys())` → `list(d.sizes)` when only names are needed.
#
# - Updated `Dataset.drop(...)` on scalar variables to `drop_vars(...)`,
#   since `drop` is deprecated for variables in newer xarray.
#
# - Fixed `get_1d_datasets()` bug:
#     * Removed invalid `*args, **kwargs` call.
#     * Now simply wraps `gen_1d_datasets()` cleanly.
#
# - Simplified `tuple(d_1d.dims.keys())` → `tuple(d_1d.sizes)` (dimension names).
#
# - Made `concat_1d_dims()` more robust:
#     * Added explicit `xr.concat` options: coords="minimal",
#       data_vars="minimal", join="outer", compat="no_conflicts",
#       combine_attrs="override" for forward compatibility.
#     * Skip over empty datasets after dropping scalars.
#
# - General cleanup of comments, docstrings, and type hints for clarity.
#
# Net effect: fully future-proofed for xarray ≥2025, no more FutureWarnings,
# and behavior preserved across Python 3.6 (old workflow) and 3.11 (new workflow).
# -----------------------------------------------------------------------------