// code by jph
package ch.alpine.subare.td;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.rate.ConstantLearningRate;
import ch.alpine.subare.rate.DefaultLearningRate;
import ch.alpine.subare.rate.LearningRate;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.util.SimpleTestModel;
import ch.alpine.subare.util.SimpleTestModels;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.RealScalar;

class DoubleSarsaTest {
  @ParameterizedTest
  @EnumSource
  void testExact(SarsaType sarsaType) {
    DiscreteModel discreteModel = SimpleTestModel.INSTANCE;
    LearningRate learningRate = DefaultLearningRate.of(RealScalar.of(2.3), RealScalar.of(0.6));
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel, RealScalar.ZERO);
    DiscreteQsa qsa1 = DiscreteQsa.build(discreteModel, RealScalar.ZERO);
    DiscreteQsa qsa2 = DiscreteQsa.build(discreteModel, RealScalar.ZERO);
    StateActionCounter sac = new DiscreteStateActionCounter();
    StateActionCounter sac1 = new DiscreteStateActionCounter();
    StateActionCounter sac2 = new DiscreteStateActionCounter();
    PolicyBase policy = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac);
    PolicyBase policy1 = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa1, sac1);
    PolicyBase policy2 = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa2, sac2);
    DoubleSarsa doubleSarsa = sarsaType.doubleSarsa(discreteModel, learningRate, qsa1, qsa2, sac1, sac2, policy1, policy2);
    ExploringStarts.batch(discreteModel, policy, 2, doubleSarsa); // nstep > 1 required
    // DiscreteUtils.print(doubleSarsa.qsa());
    // TODO investigate why this results in numeric precision
    SimpleTestModels._checkExactNumeric(doubleSarsa.qsa());
  }

  @ParameterizedTest
  @EnumSource
  void testExact2(SarsaType sarsaType) {
    DiscreteModel discreteModel = SimpleTestModel.INSTANCE;
    LearningRate learningRate = ConstantLearningRate.one();
    DiscreteQsa qsa = DiscreteQsa.build(discreteModel, RealScalar.ZERO);
    DiscreteQsa qsa1 = DiscreteQsa.build(discreteModel, RealScalar.ZERO);
    DiscreteQsa qsa2 = DiscreteQsa.build(discreteModel, RealScalar.ZERO);
    StateActionCounter sac = new DiscreteStateActionCounter();
    StateActionCounter sac1 = new DiscreteStateActionCounter();
    StateActionCounter sac2 = new DiscreteStateActionCounter();
    PolicyBase policy = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac);
    PolicyBase policy1 = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa1, sac1);
    PolicyBase policy2 = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa2, sac2);
    DoubleSarsa doubleSarsa = sarsaType.doubleSarsa(discreteModel, learningRate, qsa1, qsa2, sac1, sac2, policy1, policy2);
    ExploringStarts.batch(discreteModel, policy, 2, doubleSarsa); // nstep > 1 required
    // DiscreteUtils.print(doubleSarsa.qsa());
    SimpleTestModels._checkExact(doubleSarsa.qsa());
  }
}
