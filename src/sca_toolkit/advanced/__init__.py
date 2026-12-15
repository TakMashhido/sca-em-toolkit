"""Advanced, hybrid and cutting-edge side-channel distinguishers.

- higher_order:  second-order CPA that defeats first-order Boolean masking.
- ddla:          non-profiled deep-learning SCA (Timon, TCHES 2019).
- ensemble:      model/score ensembling (Perin et al., TCHES 2020).
- transfer:      cross-device standardisation for portability.
- sasca:         soft-analytical SCA by belief propagation (Veyrat-Charvillon
                 et al., ASIACRYPT 2014).
"""
from . import higher_order, ddla, ensemble, transfer, sasca

__all__ = ["higher_order", "ddla", "ensemble", "transfer", "sasca"]
