// code by jph
package ch.alpine.subare.mc;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SmallModel;
import ch.alpine.subare.pol.Policy;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.util.ExploringStarts;
import ch.alpine.subare.util.SimpleTestModel;
import ch.alpine.subare.util.SimpleTestModels;

class MonteCarloExploringStartsTest {
  @Test
  void testSimple() {
    DiscreteModel monteCarloInterface = SimpleTestModel.INSTANCE;
    MonteCarloExploringStarts mces = new MonteCarloExploringStarts((SmallModel) monteCarloInterface);
    Policy policy = PolicyType.EGREEDY.bestEquiprobable((SmallModel) monteCarloInterface, mces.qsa(), mces.sac());
    ExploringStarts.batch(monteCarloInterface, policy, mces);
    // DiscreteUtils.print(mces.qsa());
    SimpleTestModels._checkExact(mces.qsa());
  }
}
