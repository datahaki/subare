// code by jph
package ch.alpine.subnet.lay;

import java.util.random.RandomGenerator;

import ch.alpine.subnet.opt.NetOptimizable;
import ch.alpine.subnet.opt.NetOptimizer;
import ch.alpine.subnet.opt.NetOptimizers;
import ch.alpine.subnet.reg.NetRegularization;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

/** intermediate interface helps to distinguish
 * layers with trainable parameters from param-free layers
 * 
 * param-free layers could still extend from here
 * initialize = do nothing
 * parameters = {}
 * gradient = {}
 * increment = do nothing */
public interface TrainableNetLayer extends NetLayer, NetOptimizable {
  /** Parametric Layers:
   * Layers that contain internal variables (weights and biases) that are adjusted and
   * optimized during training (e.g., Dense / Linear layers, convolutional layers).
   * 
   * Layers whose parameters receive gradients during back propagation and are updated
   * by the optimizer. */
  void initialize(RandomGenerator randomGenerator);

  /** e.g. for dropout layer
   * 
   * @param isTraining */
  default void setTraining(boolean isTraining) {
    // TODO term "inference" !?
  }

  /** @return may also be of type Scalar */
  Tensor parameters();

  void setRegularization(NetRegularization netRegularization);

  /** note:
   * for certain {@link NetOptimizer} the weight decay does not
   * show in the loss function
   * 
   * @return contribution to loss by weight regularization
   * @see NetOptimizers */
  Scalar reg_loss(boolean decayInLoss);
}
