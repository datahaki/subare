// code by jph
package ch.alpine.subare.pol;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.Tensor;

/** a policy is a function that maps a state-action pair to a real number,
 * i.e. the probability that a given action is taken when in given state.
 * 
 * <p>The domain is identical to that of a {@link QsaInterface}
 * 
 * <p>Since a PolicyInterface outputs probabilities, the additional constraint holds:
 * sum_a pi(a|s) == 1 for all states s */
public interface Policy {
  DiscreteModel discreteModel();

  /** @param state
   * @return probability distribution over all possible actions for given state
   * empty tensor if state is terminal */
  Tensor pdf(Tensor state);
}
