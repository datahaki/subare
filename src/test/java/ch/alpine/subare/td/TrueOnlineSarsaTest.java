// code by jph
package ch.alpine.subare.td;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.subare.mod.MonteCarloInterface;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.rate.ConstantLearningRate;
import ch.alpine.subare.rate.LearningRate;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.util.ExactFeatureMapper;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.util.FeatureWeight;
import ch.alpine.subare.util.SimpleTestModel;
import ch.alpine.subare.util.SimpleTestModels;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.FeatureMapper;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.sca.Chop;

class TrueOnlineSarsaTest {
  @ParameterizedTest
  @EnumSource
  void testExact(SarsaType sarsaType) {
    MonteCarloInterface monteCarloInterface = SimpleTestModel.INSTANCE;
    FeatureMapper featureMapper = ExactFeatureMapper.of(monteCarloInterface);
    LearningRate learningRate = ConstantLearningRate.of(Rational.HALF);
    FeatureWeight w = new FeatureWeight(featureMapper);
    QsaInterface qsa = DiscreteQsa.build(monteCarloInterface);
    StateActionCounter sac = new DiscreteStateActionCounter();
    PolicyBase policy = PolicyType.EGREEDY.bestEquiprobable(monteCarloInterface, qsa, sac);
    TrueOnlineSarsa trueOnlineSarsa = sarsaType.trueOnline(SimpleTestModel.INSTANCE, RealScalar.ONE, featureMapper, //
        learningRate, w, sac, policy);
    ExploringStarts.batch(monteCarloInterface, policy, trueOnlineSarsa);
    // DiscreteUtils.print(trueOnlineSarsa.qsa());
    SimpleTestModels._checkExact(trueOnlineSarsa.qsa());
  }

  @ParameterizedTest
  @EnumSource
  void testLambda(SarsaType sarsaType) {
    MonteCarloInterface monteCarloInterface = SimpleTestModel.INSTANCE;
    FeatureMapper featureMapper = ExactFeatureMapper.of(monteCarloInterface);
    LearningRate learningRate = ConstantLearningRate.of(Rational.HALF);
    FeatureWeight w = new FeatureWeight(featureMapper);
    QsaInterface qsa = DiscreteQsa.build(monteCarloInterface);
    StateActionCounter sac = new DiscreteStateActionCounter();
    PolicyBase policy = PolicyType.EGREEDY.bestEquiprobable(monteCarloInterface, qsa, sac);
    TrueOnlineSarsa trueOnlineSarsa = sarsaType.trueOnline(SimpleTestModel.INSTANCE, RealScalar.of(0.9), featureMapper, //
        learningRate, w, sac, policy);
    for (int index = 0; index < 10; ++index) {
      ExploringStarts.batch(monteCarloInterface, policy, trueOnlineSarsa);
    }
    DiscreteQsa discreteQsa = trueOnlineSarsa.qsa();
    // DiscreteUtils.print(trueOnlineSarsa.qsa());
    String s = "{{0,1,3},{1,1,1},{2,0,0},{0,1,3},{1,1,1},{2,0,0},{0,1,3},{1,1,1},{2,0,0}}";
    for (Tensor kyv : Tensors.fromString(s)) {
      Scalar value = discreteQsa.value(kyv.get(0), kyv.get(1));
      Chop._03.requireClose(value, kyv.get(2));
    }
    // TODO doesn't work
    // SimpleTestModels._checkClose(qsa);
  }
}
