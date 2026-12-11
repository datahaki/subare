// code by jph
package ch.alpine.subnet.reg;

import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

/** several cases:
 * if decayInLoss == true and L1Regularization is used: only 0 is added
 * if decayInLoss == true and L2Regularization is used: only 0 is added
 * if decayInLoss = false and L1Regularization is used: only 0 is added
 * if decayInLoss = false and L2Regularization is used: weight decay is added */
public interface NetRegularization {
  Scalar penalty(boolean decayInLoss, Tensor weights);

  Tensor gradient(boolean decayInLoss, Tensor weights);

  Tensor sneakDecay(boolean decayInLoss, Tensor weights);

  Tensor addSneakDecay(Tensor delta, boolean decayInLoss, Tensor weights);
}
