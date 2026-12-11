package ch.alpine.subnet.lay;

import java.io.Serializable;
import java.util.Objects;

import ch.alpine.subnet.reg.NetRegularization;
import ch.alpine.subnet.reg.NetRegularizations;
import ch.alpine.tensor.Scalar;

public abstract class AbstractTrainableNetLayer implements TrainableNetLayer, Serializable {
  protected NetRegularization netRegularization = NetRegularizations.l2(0.001);

  @Override
  public final void setRegularization(NetRegularization netRegularization) {
    this.netRegularization = Objects.requireNonNull(netRegularization);
  }

  @Override // from TrainableNetLayer
  public final Scalar reg_loss(boolean weightDecay) {
    return netRegularization.penalty(weightDecay, parameters());
  }
}
