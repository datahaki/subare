// code by fluric
package ch.alpine.subare.analysis;

import java.util.List;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.pol.EGreedyPolicy;
import ch.alpine.subare.pol.PolicyBase;
import ch.alpine.subare.pol.PolicyType;
import ch.alpine.subare.pol.StateActionCounter;
import ch.alpine.subare.rate.ConstantLearningRate;
import ch.alpine.subare.rate.DecayedExplorationRate;
import ch.alpine.subare.td.SarsaType;
import ch.alpine.subare.util.DiscreteStateActionCounter;
import ch.alpine.subare.util.LinearExplorationRate;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.QsaInterface;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.qty.Quantity;
import ch.alpine.tensor.qty.Timing;
import ch.alpine.tensor.red.Mean;

public enum MonteCarloAlgorithms {
  ORIGINAL_SARSA {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
      StateActionCounter sac = new DiscreteStateActionCounter();
      PolicyBase policy = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac);
      return SarsaMonteCarloTrial.of(discreteModel, SarsaType.ORIGINAL, ConstantLearningRate.of(RealScalar.of(0.05)), qsa, sac, policy, 1);
    }
  },
  DOUBLE_ORIGINAL_SARSA {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      return DoubleSarsaMonteCarloTrial.of(discreteModel, SarsaType.ORIGINAL);
    }
  },
  EXPECTED_SARSA {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
      StateActionCounter sac = new DiscreteStateActionCounter();
      PolicyBase policy = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac);
      return SarsaMonteCarloTrial.of(discreteModel, SarsaType.EXPECTED, ConstantLearningRate.of(RealScalar.of(0.05)), qsa, sac, policy, 1);
    }
  },
  DOUBLE_EXPECTED_SARSA {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      return DoubleSarsaMonteCarloTrial.of(discreteModel, SarsaType.EXPECTED);
    }
  },
  QLEARNING_SARSA {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
      StateActionCounter sac = new DiscreteStateActionCounter();
      PolicyBase policy = PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac);
      return SarsaMonteCarloTrial.of(discreteModel, SarsaType.QLEARNING, ConstantLearningRate.of(RealScalar.of(0.05)), qsa, sac, policy, 1);
    }
  },
  QLEARNING_SARSA_UCB {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
      StateActionCounter sac = new DiscreteStateActionCounter();
      PolicyBase policy = PolicyType.UCB.bestEquiprobable(discreteModel, qsa, sac);
      return SarsaMonteCarloTrial.of(discreteModel, SarsaType.QLEARNING, ConstantLearningRate.of(RealScalar.of(0.05)), qsa, sac, policy, 1);
    }
  },
  QLEARNING_SARSA_LINEAR_EXPLORATION {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
      StateActionCounter sac = new DiscreteStateActionCounter();
      EGreedyPolicy policy = (EGreedyPolicy) PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac);
      policy.setExplorationRate(LinearExplorationRate.of(1000, 0.5, 0.01));
      return SarsaMonteCarloTrial.of(discreteModel, SarsaType.QLEARNING, ConstantLearningRate.of(RealScalar.of(0.05)), qsa, sac, policy, 1);
    }
  },
  QLEARNING_SARSA_EXPONENTIAL_EXPLORATION {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      DiscreteQsa qsa = DiscreteQsa.build(discreteModel);
      StateActionCounter sac = new DiscreteStateActionCounter();
      EGreedyPolicy policy = (EGreedyPolicy) PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac);
      policy.setExplorationRate(DecayedExplorationRate.of(1, 0.5));
      return SarsaMonteCarloTrial.of(discreteModel, SarsaType.QLEARNING, ConstantLearningRate.of(RealScalar.of(0.05)), qsa, sac, policy, 1);
    }
  },
  DOUBLE_QLEARNING_SARSA {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      return DoubleSarsaMonteCarloTrial.of(discreteModel, SarsaType.QLEARNING);
    }
  },
  ORIGINAL_TRUE_ONLINE_SARSA {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      return TrueOnlineMonteCarloTrial.of(discreteModel, SarsaType.ORIGINAL);
    }
  },
  EXPECTED_TRUE_ONLINE_SARSA {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      return TrueOnlineMonteCarloTrial.of(discreteModel, SarsaType.EXPECTED);
    }
  },
  QLEARNING_TRUE_ONLINE_SARSA {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      return TrueOnlineMonteCarloTrial.of(discreteModel, SarsaType.QLEARNING);
    }
  },
  MONTE_CARLO {
    @Override
    MonteCarloTrial create(DiscreteModel discreteModel) {
      QsaInterface qsa = DiscreteQsa.build(discreteModel);
      StateActionCounter sac = new DiscreteStateActionCounter();
      return new EpisodeMonteCarloTrial(discreteModel, PolicyType.EGREEDY.bestEquiprobable(discreteModel, qsa, sac));
    }
  };

  abstract MonteCarloTrial create(DiscreteModel discreteModel);

  public Tensor analyseNTimes(DiscreteModel discreteModel, int batches, //
      DiscreteQsa optimalQsa, List<DiscreteModelErrorAnalysis> errorAnalysis, int nTimes) {
    Tensor nSamples = Tensors.empty();
    Timing timing = Timing.started();
    Timing subWatch = Timing.started();
    for (int i = 0; i < nTimes; ++i) {
      nSamples.append(analyseAlgorithm(discreteModel, batches, optimalQsa, errorAnalysis));
      if (Scalars.lessThan(Quantity.of(10, "s"), subWatch.seconds())) {
        IO.println(name() + " has finished trial " + i);
        subWatch = Timing.started();
      }
    }
    IO.println("Time for executing " + name() + " " + nTimes + " times with " + batches + " batches: " + timing.seconds() + "[s]");
    return Mean.of(nSamples);
  }

  private Tensor analyseAlgorithm(DiscreteModel discreteModel, int batches, //
      DiscreteQsa optimalQsa, List<DiscreteModelErrorAnalysis> errorAnalysisList) {
    MonteCarloTrial monteCarloTrial = create(discreteModel);
    Tensor samples = Tensors.empty();
    for (int index = 0; index < batches; ++index) {
      // IO.println("starting batch " + (index + 1) + " of " + batches);
      monteCarloTrial.executeBatch();
      Tensor vector = Tensors.vector(index);
      for (DiscreteModelErrorAnalysis errorAnalysis : errorAnalysisList)
        vector.append(errorAnalysis.getError(discreteModel, optimalQsa, monteCarloTrial.qsa()));
      samples.append(vector);
    }
    return samples;
  }
}
