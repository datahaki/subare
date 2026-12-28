// code by fluric
package ch.alpine.subare.util;

import java.io.Serializable;
import java.util.HashMap;
import java.util.Map;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.val.FeatureMapper;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.UnitVector;

/** requires keys constructed by {@link StateAction}
 * 
 * the implementation initializes the features as unit vectors */
public class ExactFeatureMapper implements FeatureMapper, Serializable {
  /** @param discreteModel
   * @return */
  public static FeatureMapper of(DiscreteModel discreteModel) {
    return new ExactFeatureMapper(discreteModel);
  }

  // ---
  private final Map<Tensor, Tensor> stateToFeature = new HashMap<>();
  private final int stateActionSize;

  private ExactFeatureMapper(DiscreteModel discreteModel) {
    // count the number of possible state-action pairs first
    stateActionSize = discreteModel.allStates().stream() //
        // .filter(Predicate.not(discreteModel::isTerminal)) //
        .mapToInt(state -> discreteModel.actions(state).length()) //
        .sum();
    int index = -1;
    for (Tensor state : discreteModel.allStates())
      for (Tensor action : discreteModel.actions(state))
        stateToFeature.put(StateAction.key(state, action), //
            UnitVector.of(stateActionSize, ++index));
  }

  @Override // from FeatureMapper
  public Tensor getFeature(Tensor key) {
    return stateToFeature.get(key);
  }

  @Override // from FeatureMapper
  public int featureSize() {
    return stateActionSize; // one-to-one mapping
  }
}
