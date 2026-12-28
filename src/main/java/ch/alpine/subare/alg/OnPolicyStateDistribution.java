// code by jph
package ch.alpine.subare.alg;

import java.util.Map;
import java.util.Map.Entry;

import ch.alpine.subare.api.ActionValueInterface;
import ch.alpine.subare.api.AviUtil;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.val.DiscreteVs;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

/** box in 9.2, p.161
 * 
 * output is denoted with eta: S -> R */
public record OnPolicyStateDistribution(DiscreteModel discreteModel, Policy policy) {
  public DiscreteVs iterate(DiscreteVs vs_old) {
    AviUtil aviUtil = new AviUtil((ActionValueInterface) discreteModel);
    DiscreteVs vs_new = vs_old.discounted(RealScalar.ZERO);
    for (Tensor state : discreteModel.allStates()) {
      Tensor pdf = policy.pdf(state);
      int index = 0;
      for (Tensor action : discreteModel.actions(state)) {
        Scalar pi = pdf.Get(index);
        Scalar value = vs_old.value(state);
        Map<Tensor, Scalar> map = aviUtil.transitionProbabilities(state, action);
        for (Entry<Tensor, Scalar> entry : map.entrySet()) {
          vs_new.increment(entry.getKey(), pi.multiply(entry.getValue()).multiply(value));
        }
        ++index;
      }
    }
    return vs_new;
  }
}
