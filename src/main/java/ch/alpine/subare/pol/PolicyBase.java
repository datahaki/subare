// code by jph, fluric
package ch.alpine.subare.pol;

import ch.alpine.subare.alg.BaseIteration;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.subare.val.VsInterface;
import ch.alpine.tensor.Tensor;

public abstract class PolicyBase implements Policy, QsaInterfaceSupplier, StateActionCounterSupplier {
  protected final DiscreteModel discreteModel;
  protected StateActionCounter sac;
  protected QsaInterface qsa;

  protected PolicyBase(DiscreteModel discreteModel, QsaInterface qsa, StateActionCounter sac) {
    this.discreteModel = discreteModel;
    this.sac = sac;
    this.qsa = qsa;
  }

  protected PolicyBase(DiscreteModel discreteModel, VsInterface vs, StateActionCounter sac) {
    this.discreteModel = discreteModel;
    this.sac = sac;
    // might be inefficient or even stale information
    this.qsa = getQsaFromVs(discreteModel, vs);
  }

  @Override
  public final DiscreteModel discreteModel() {
    return discreteModel;
  }

  public final void setQsa(QsaInterface qsa) {
    this.qsa = qsa;
  }

  @Override // from QsaInterfaceSupplier
  public final QsaInterface qsaInterface() {
    return qsa;
  }

  public final void setSac(StateActionCounter sac) {
    this.sac = sac;
  }

  @Override // from StateActionCounterSupplier
  public final StateActionCounter sac() {
    return sac;
  }

  public abstract PolicyBase copy();

  /** @param discreteModel
   * @param vs
   * @return */
  public static QsaInterface getQsaFromVs(DiscreteModel discreteModel, VsInterface vs) {
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
    for (Tensor state : discreteModel.allStates())
      for (Tensor action : discreteModel.actions(state))
        qsa.assign(state, action, BaseIteration.qsa(discreteModel, state, action, vs));
    return qsa;
  }
}
