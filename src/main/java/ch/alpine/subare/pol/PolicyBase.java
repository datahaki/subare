// code by jph, fluric
package ch.alpine.subare.pol;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.subare.val.VsInterface;

public abstract class PolicyBase implements Policy, QsaInterfaceSupplier, StateActionCounterSupplier {
  protected final DiscreteModel discreteModel;
  protected StateActionCounter sac;
  protected QsaInterface qsa;

  protected PolicyBase(DiscreteModel discreteModel, QsaInterface qsa, StateActionCounter sac) {
    this.discreteModel = discreteModel;
    this.sac = sac;
    this.qsa = qsa;
  }

  @Override
  public DiscreteModel discreteModel() {
    return discreteModel;
  }

  protected PolicyBase(DiscreteModel discreteModel, VsInterface vs, StateActionCounter sac) {
    this.discreteModel = discreteModel;
    this.sac = sac;
    // might be inefficient or even stale information
    this.qsa = DiscreteUtils.getQsaFromVs(discreteModel, vs);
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
}
