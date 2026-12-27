// code by fluric, jph
package ch.alpine.subare.td;

import ch.alpine.subare.api.FullDiscreteModel;
import ch.alpine.subare.api.MonteCarloInterface;
import ch.alpine.subare.pol.PolicyExt;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.rate.LearningRate;
import ch.alpine.subare.util.FeatureWeight;
import ch.alpine.subare.val.FeatureMapper;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.Scalar;

public enum SarsaType {
  ORIGINAL {
    @Override
    SarsaEvaluation sarsaEvaluation(FullDiscreteModel discreteModel) {
      return new OriginalSarsaEvaluation(discreteModel);
    }
  },
  EXPECTED {
    @Override
    SarsaEvaluation sarsaEvaluation(FullDiscreteModel discreteModel) {
      return new ExpectedSarsaEvaluation(discreteModel);
    }
  },
  QLEARNING {
    @Override
    SarsaEvaluation sarsaEvaluation(FullDiscreteModel discreteModel) {
      return new QLearningSarsaEvaluation(discreteModel);
    }
  };

  abstract SarsaEvaluation sarsaEvaluation(FullDiscreteModel discreteModel);

  public Sarsa sarsa( //
      FullDiscreteModel discreteModel, //
      LearningRate learningRate, //
      QsaInterface qsa, //
      StateActionCounter sac, //
      PolicyExt policy) {
    return new Sarsa(sarsaEvaluation(discreteModel), discreteModel, learningRate, qsa, sac, policy);
  }

  public DoubleSarsa doubleSarsa( //
      FullDiscreteModel discreteModel, //
      LearningRate learningRate, //
      QsaInterface qsa1, QsaInterface qsa2, //
      StateActionCounter sac1, StateActionCounter sac2, //
      PolicyExt policy1, PolicyExt policy2) {
    return new DoubleSarsa(sarsaEvaluation(discreteModel), discreteModel, learningRate, qsa1, qsa2, sac1, sac2, policy1, policy2);
  }

  /** @param monteCarloInterface
   * @param lambda in [0, 1] Figure 12.14 in the book suggests that lambda in [0.8, 0.9] tends to be a good choice */
  public TrueOnlineSarsa trueOnline( //
      MonteCarloInterface monteCarloInterface, //
      Scalar lambda, //
      FeatureMapper featureMapper, //
      LearningRate learningRate, //
      FeatureWeight w, //
      StateActionCounter sac, //
      PolicyExt policy) {
    return new TrueOnlineSarsa(monteCarloInterface, sarsaEvaluation(monteCarloInterface), lambda, featureMapper, learningRate, w, sac, policy);
  }

  public DoubleTrueOnlineSarsa doubleTrueOnline( //
      MonteCarloInterface monteCarloInterface, //
      Scalar lambda, //
      FeatureMapper featureMapper, //
      LearningRate learningRate, //
      FeatureWeight w1, FeatureWeight w2, //
      StateActionCounter sac1, StateActionCounter sac2, //
      PolicyExt policy1, PolicyExt policy2) {
    return new DoubleTrueOnlineSarsa( //
        monteCarloInterface, //
        sarsaEvaluation(monteCarloInterface), //
        lambda, featureMapper, learningRate, w1, w2, sac1, sac2, policy1, policy2);
  }
}
