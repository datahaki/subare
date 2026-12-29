// code by jph and fluric
package ch.alpine.subare.td;

import ch.alpine.subare.pol.Policy;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;

interface SarsaEvaluation {
  Scalar evaluate(Tensor state, Policy policy);

  /** The action probabilities are chosen according to policy1 and then added up by the qsa of policy2
   * 
   * @param state
   * @param policy1
   * @param policy2
   * @return qsa value */
  Scalar crossEvaluate(Tensor state, Policy policy1, Policy policy2);
}
