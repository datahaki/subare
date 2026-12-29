// code by jph
package ch.alpine.subare.pol;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.math.FairArg;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;

enum StaticHelper {
  ;
  public static Tensor getBestActions(DiscreteModel discreteModel, QsaInterface qsa, Tensor state) {
    Tensor actions = discreteModel.actions(state);
    Tensor va = TensorMap.of(action -> qsa.value(state, action), actions);
    FairArg fairArgMax = FairArg.max(va);
    return Tensor.of(fairArgMax.options().stream().map(actions::get));
  }
}
