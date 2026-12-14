// code by gemini
package ch.alpine.subnet.lay;

import java.io.Serializable;
import java.util.List;
import java.util.Objects;
import java.util.random.RandomGenerator;

import ch.alpine.subnet.reg.NetRegularization;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.TensorZip;
import ch.alpine.tensor.alg.TensorRank;
import ch.alpine.tensor.alg.VectorQ;
import ch.alpine.tensor.nrm.Vector2NormSquared;
import ch.alpine.tensor.red.Entrywise;
import ch.alpine.tensor.red.Total;
import ch.alpine.tensor.sca.pow.Sqrt;

public class RMSLayer implements TrainableNetLayer, Serializable {
  private static final Scalar EPS = RealScalar.of(1E-12);
  // ---
  private Tensor gamma = null;
  private transient Tensor rmsx; // Scalar, 1D [seq], or 2D [batch, seq]
  private transient Tensor xhat; // same rank/shape as input
  private transient Tensor gG; // 1D vector with same length as gamma

  private static Scalar rowRms(Tensor row) {
    Scalar meanSq = Vector2NormSquared.of(row).divide(RealScalar.of(row.length()));
    return Sqrt.FUNCTION.apply(meanSq.add(EPS));
  }

  private static Tensor computeRms(Tensor t) {
    if (VectorQ.of(t))
      return rowRms(t);
    return TensorMap.of(RMSLayer::computeRms, t);
  }

  private static Tensor divideByRms(Tensor t, Tensor rms) {
    if (VectorQ.of(t))
      return t.divide((Scalar) rms);
    return TensorZip.of(RMSLayer::divideByRms, t, rms);
  }

  private static Tensor scaleByGamma(Tensor t, Tensor gamma) {
    if (VectorQ.of(t))
      return Entrywise.mul().apply(t, gamma);
    return TensorMap.of(row -> scaleByGamma(row, gamma), t);
  }

  private static Tensor backRow(Tensor gradRow, Tensor xhatRow, Scalar rmsRow, Scalar d, Tensor gamma) {
    Tensor u = Entrywise.mul().apply(gradRow, gamma);
    Scalar dot = (Scalar) Total.of(Entrywise.mul().apply(u, xhatRow));
    return u.subtract(xhatRow.multiply(dot.divide(d))).divide(rmsRow);
  }

  private static Tensor backRecursive(Tensor grad, Tensor xh, Tensor rms, Scalar d, Tensor gamma) {
    if (VectorQ.of(grad))
      return backRow(grad, xh, (Scalar) rms, d, gamma);
    return TensorZip.of(args -> backRecursive(args.get(0), args.get(1), args.get(2), d, gamma), List.of(grad, xh, rms), 1);
  }

  private static Tensor sumToVector(Tensor t) {
    while (TensorRank.of(t) > 1)
      t = Total.of(t);
    return t;
  }

  private static Tensor inferOnesLikeLastDim(Tensor t) {
    while (!VectorQ.of(t))
      t = t.ref(0);
    return t.maps(Scalar::one);
  }

  @Override
  public Tensor forward(Tensor x) {
    if (Objects.isNull(gamma))
      gamma = inferOnesLikeLastDim(x);
    rmsx = computeRms(x);
    xhat = divideByRms(x, rmsx);
    return scaleByGamma(xhat, gamma);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    if (Objects.isNull(gamma))
      gamma = inferOnesLikeLastDim(X);
    rmsx = computeRms(X);
    xhat = divideByRms(X, rmsx);
    return scaleByGamma(xhat, gamma);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    gG = sumToVector(Entrywise.mul().apply(gradOutput, xhat));
    return backRecursive(gradOutput, xhat, rmsx, d(), gamma);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    gG = sumToVector(Entrywise.mul().apply(gradOutput, xhat));
    return backRecursive(gradOutput, xhat, rmsx, d(), gamma);
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    // gamma is all ones
  }

  @Override
  public Tensor parameters() {
    return gamma;
  }

  @Override
  public Tensor gradient(boolean decayInLoss) {
    return gG;
  }

  @Override
  public void setRegularization(NetRegularization netRegularization) {
  }

  @Override
  public Scalar reg_loss(boolean decayInLoss) {
    return RealScalar.ZERO;
  }

  @Override
  public void step(Tensor delta, boolean decayInLoss, Scalar eta) {
    gamma = gamma.add(delta.multiply(eta.negate()));
  }

  private Scalar d() {
    return RealScalar.of(gamma.length());
  }

  @Override
  public String toString() {
    return "RMSLayer";
  }
}
