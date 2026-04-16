import copy
import collections.abc

from sklearn.model_selection import ParameterGrid
from omegaconf import OmegaConf


def update_nested_dic(d: dict, u: dict):
    """
    This method allows to update one dictionary with a subdictionary in the situation
    where there can be nested dictionaries. Only the entries whose keys are present in
    u will be updated in d.
    :param d: full reference dictionary
    :param u: update dictionary which only has a subset of d's keys
    :return: d updated with the values of u
    """
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = update_nested_dic(d.get(k, {}), v)
        else:
            d[k] = v
    return d


def decouple_covar_params(grid_l):
    final_grid_l = []
    for dic in grid_l:
        sub_d = {}
        for key, val in dic.items():
            if " () " in key:
                cc_names = key.split(" () ")
                assert len(cc_names) == len(val), (
                    "format error in grid matching parameters: {}".format(grid_l))
                for name, value in zip(cc_names, val):
                    sub_d[name] = value
            else:
                sub_d[key] = val
        final_grid_l.append(sub_d)
    return final_grid_l


def get_variant_cfgs(variants, grid, prefix):
    res = {}
    grid = list(ParameterGrid(grid))
    grid = decouple_covar_params(grid)
    if len(variants) == 0:
        variants = {"": {}}
    for var_name, var in variants.items():
        for config in grid:
            subdic = copy.deepcopy(var)
            config_name = f"{prefix}-{var_name}"
            for concat_name, val in config.items():
                layers = concat_name.split("|")
                subdic = recurrent_update(subdic, layers, val)
                if layers[-2] in ["rna", "atac", "adt", "fish"]:
                    param_prefix_name = "{}-{}".format(layers[-2], layers[-1])
                else:
                    param_prefix_name = layers[-1]
                config_name += "_{}[{}]".format(param_prefix_name, val)
            final_name = config_name
            res[final_name] = copy.deepcopy(subdic)
    return res


def recurrent_update(dic, list_keys, val):
    if len(list_keys) == 1:
        dic[list_keys[0]] = val
        return dic
    else:
        if list_keys[0] not in dic.keys():
            dic[list_keys[0]] = {}
        dic[list_keys[0]] = recurrent_update(dic[list_keys[0]], list_keys[1:], val)
        return dic


def format_run_cfgs(cfg):
    run_cfgs = {}
    grid = OmegaConf.to_container(cfg["grid"])
    variants = OmegaConf.to_container(cfg["variants"])
    flat_variants = get_variant_cfgs(grid=grid, variants=variants, prefix="iot")

    for cfg_name, cfg_var in flat_variants.items():
        add_cfg = copy.deepcopy(cfg["run"])
        update_nested_dic(add_cfg, cfg_var)
        run_cfgs[cfg_name] = add_cfg
    return run_cfgs
