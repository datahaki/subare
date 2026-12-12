// code by gemini
package ch.alpine.subnet.lay.att;

import java.io.Serializable;
import java.util.random.RandomGenerator;

import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.subnet.reg.NetRegularization;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;

public class PreLnTransformerBlock implements TrainableNetLayer, Serializable {
  private final TrainableNetLayer norm1;
  private final TrainableNetLayer attention;
  private final TrainableNetLayer norm2;
  private final TrainableNetLayer mlp;
  private transient Tensor cachedX;
  private transient Tensor cachedH;

  public PreLnTransformerBlock(TrainableNetLayer norm1, TrainableNetLayer attention, TrainableNetLayer norm2, TrainableNetLayer mlp) {
    this.norm1 = norm1;
    this.attention = attention;
    this.norm2 = norm2;
    this.mlp = mlp;
  }

  @Override
  public Tensor forward(Tensor x) {
    cachedX = x;
    Tensor n1 = norm1.forward(x);
    Tensor a = attention.forward(n1);
    Tensor h = x.add(a);
    cachedH = h;
    Tensor n2 = norm2.forward(h);
    Tensor m = mlp.forward(n2);
    return h.add(m);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    cachedX = X;
    Tensor n1 = norm1.forwardBatch(X);
    Tensor a = attention.forwardBatch(n1);
    Tensor h = X.add(a);
    cachedH = h;
    Tensor n2 = norm2.forwardBatch(h);
    Tensor m = mlp.forwardBatch(n2);
    return h.add(m);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    Tensor gradM = mlp.back(gradOutput);
    Tensor gradN2 = norm2.back(gradM);
    Tensor gradH = gradOutput.add(gradN2);
    Tensor gradA = attention.back(gradH);
    Tensor gradN1 = norm1.back(gradA);
    return gradH.add(gradN1);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    Tensor gradM = mlp.backBatch(gradOutput);
    Tensor gradN2 = norm2.backBatch(gradM);
    Tensor gradH = gradOutput.add(gradN2);
    Tensor gradA = attention.backBatch(gradH);
    Tensor gradN1 = norm1.backBatch(gradA);
    return gradH.add(gradN1);
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    norm1.initialize(randomGenerator);
    attention.initialize(randomGenerator);
    norm2.initialize(randomGenerator);
    mlp.initialize(randomGenerator);
  }

  @Override
  public Tensor parameters() {
    return Tensors.of(norm1.parameters(), attention.parameters(), norm2.parameters(), mlp.parameters());
  }

  @Override
  public Tensor gradient(boolean decayInLoss) {
    return Tensors.of(norm1.gradient(decayInLoss), attention.gradient(decayInLoss), norm2.gradient(decayInLoss), mlp.gradient(decayInLoss));
  }

  @Override
  public void step(Tensor delta, boolean decayInLoss, Scalar eta) {
    norm1.step(delta.get(0), decayInLoss, eta);
    attention.step(delta.get(1), decayInLoss, eta);
    norm2.step(delta.get(2), decayInLoss, eta);
    mlp.step(delta.get(3), decayInLoss, eta);
  }

  @Override
  public void setRegularization(NetRegularization netRegularization) {
    // TODO Auto-generated method stub
  }

  @Override
  public Scalar reg_loss(boolean decayInLoss) {
    // TODO Auto-generated method stub
    return null;
  }
}
