// code by gemini
package ch.alpine.subare.net.lay;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;

import ch.alpine.subare.net.reg.L2Regularization;
import ch.alpine.subare.net.reg.NetRegularization;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Dot;
import ch.alpine.tensor.alg.Transpose;
import ch.alpine.tensor.api.ScalarUnaryOperator;
import ch.alpine.tensor.ext.PackageTestAccess;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.nrm.Vector1Norm;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.red.Max;
import ch.alpine.tensor.sca.exp.Exp;
import ch.alpine.tensor.sca.pow.Sqrt;

/** Scaled dot-product self-attention layer without bias. */
public class SelfAttentionLayer implements TrainableNetLayer, Serializable {
  private static final Scalar _0 = RealScalar.of(0.0);
  private static final Scalar NEG_INF = RealScalar.of(-1e9);

  private record StepCache(Tensor x, Tensor q, Tensor k, Tensor v, Tensor p) {
  }

  public static SelfAttentionLayer of(int d_model, int d_k, boolean causal) {
    return new SelfAttentionLayer(d_model, d_k, causal);
  }

  private final int d_model;
  private final int d_k;
  private final boolean causal;
  private final Scalar scale;
  @PackageTestAccess
  Tensor Wq;
  @PackageTestAccess
  Tensor Wk;
  @PackageTestAccess
  Tensor Wv;
  public NetRegularization netRegularization = new L2Regularization(RealScalar.of(0.001));
  private transient List<StepCache> caches;
  transient Tensor outputCache;
  private transient Tensor gWq;
  private transient Tensor gWk;
  private transient Tensor gWv;

  protected SelfAttentionLayer(int d_model, int d_k, boolean causal) {
    this.d_model = d_model;
    this.d_k = d_k;
    this.causal = causal;
    this.scale = Sqrt.FUNCTION.apply(RealScalar.of(d_k)).reciprocal();
    List<Integer> dims = List.of(d_model, d_k);
    Wq = ConstantArray.of(DoubleScalar.INDETERMINATE, dims);
    Wk = ConstantArray.of(DoubleScalar.INDETERMINATE, dims);
    Wv = ConstantArray.of(DoubleScalar.INDETERMINATE, dims);
  }

  private static Tensor softmaxRow(Tensor row) {
    Scalar first = row.Get(0);
    Scalar maxVal = row.stream().skip(1).map(Scalar.class::cast).reduce(first, Max::of);
    ScalarUnaryOperator expShift = s -> Exp.FUNCTION.apply(s.subtract(maxVal));
    Tensor expRow = row.maps(expShift);
    return expRow.divide(Vector1Norm.of(expRow));
  }

  private Tensor attendSingle(Tensor x, int slot) {
    int tLen = x.length();
    Tensor q = x.dot(Wq);
    Tensor k = x.dot(Wk);
    Tensor v = x.dot(Wv);
    Tensor scores = q.dot(Transpose.of(k)).multiply(scale);
    if (causal) {
      for (int i = 0; i < tLen; i++) {
        for (int j = i + 1; j < tLen; j++) {
          scores.set(NEG_INF, i, j);
        }
      }
    }
    Tensor p = Tensor.of(scores.stream().map(SelfAttentionLayer::softmaxRow));
    caches.set(slot, new StepCache(x, q, k, v, p));
    return p.dot(v);
  }

  private Tensor backSingle(Tensor gradOutput, int slot) {
    StepCache cache = caches.get(slot);
    int tLen = cache.x().length();
    Tensor dP = gradOutput.dot(Transpose.of(cache.v()));
    Tensor dV = Transpose.of(cache.p()).dot(gradOutput);
    Tensor dS = Array.same(_0, List.of(tLen, tLen));
    for (int i = 0; i < tLen; i++) {
      Tensor pRow = cache.p().get(i);
      Tensor dpRow = dP.get(i);
      Scalar dotPdp = (Scalar) Dot.of(pRow, dpRow);
      for (int j = 0; j < tLen; j++) {
        if (!causal || j <= i) {
          Scalar diff = dpRow.Get(j).subtract(dotPdp);
          dS.set(pRow.Get(j).multiply(diff), i, j);
        }
      }
    }
    Tensor scaledDs = dS.multiply(scale);
    Tensor dQ = scaledDs.dot(cache.k());
    Tensor dK = Transpose.of(scaledDs).dot(cache.q());
    Tensor xT = Transpose.of(cache.x());
    gWq = gWq.add(xT.dot(dQ));
    gWk = gWk.add(xT.dot(dK));
    gWv = gWv.add(xT.dot(dV));
    return dQ.dot(Transpose.of(Wq)) //
        .add(dK.dot(Transpose.of(Wk))) //
        .add(dV.dot(Transpose.of(Wv)));
  }

  private void resetGradients() {
    List<Integer> dims = List.of(d_model, d_k);
    gWq = Array.same(_0, dims);
    gWk = Array.same(_0, dims);
    gWv = Array.same(_0, dims);
  }

  @Override // from NetLayer
  public Tensor forward(Tensor x) {
    caches = new ArrayList<>(List.of(null));
    return outputCache = attendSingle(x, 0);
  }

  @Override // from NetLayer
  public Tensor forwardBatch(Tensor X) {
    int batchSize = X.length();
    caches = new ArrayList<>(batchSize);
    for (int b = 0; b < batchSize; b++) {
      caches.add(null);
    }
    Tensor out = Array.same(_0, List.of(batchSize, X.get(0).length(), d_k));
    for (int b = 0; b < batchSize; b++) {
      out.set(attendSingle(X.get(b), b), b);
    }
    return outputCache = out;
  }

  @Override // from NetLayer
  public Tensor back(Tensor gradOutput) {
    resetGradients();
    return backSingle(gradOutput, 0);
  }

  @Override // from NetLayer
  public Tensor backBatch(Tensor gradOutput) {
    resetGradients();
    int batchSize = gradOutput.length();
    Tensor gradInput = Array.same(_0, List.of(batchSize, gradOutput.get(0).length(), d_model));
    for (int b = 0; b < batchSize; b++) {
      gradInput.set(backSingle(gradOutput.get(b), b), b);
    }
    return gradInput;
  }

  @Override // from TrainableNetLayer
  public void initialize(RandomGenerator randomGenerator) {
    Scalar sigma = Sqrt.FUNCTION.apply(RealScalar.of(2.0 / d_model));
    Distribution distribution = NormalDistribution.of(sigma.zero(), sigma);
    List<Integer> dims = List.of(d_model, d_k);
    Wq = RandomVariate.of(distribution, randomGenerator, dims);
    Wk = RandomVariate.of(distribution, randomGenerator, dims);
    Wv = RandomVariate.of(distribution, randomGenerator, dims);
  }

  @Override // from TrainableNetLayer
  public Tensor parameters() {
    return Tensors.of(Wq, Wk, Wv);
  }

  @Override // from TrainableNetLayer
  public final Scalar reg_loss(boolean weightDecay) {
    return netRegularization.penalty(weightDecay, parameters());
  }

  @Override // from NetOptimizable
  public Tensor gradient(boolean decayInLoss) {
    Tensor regGrad = netRegularization.gradient(decayInLoss, parameters());
    return Tensors.of( //
        gWq.add(regGrad.get(0)), //
        gWk.add(regGrad.get(1)), //
        gWv.add(regGrad.get(2)));
  }

  @Override // from NetOptimizable
  public void step(boolean decayInLoss, Tensor delta, Scalar eta) {
    Scalar etaNegate = eta.negate();
    Tensor regSneak = netRegularization.sneakDecay(decayInLoss, parameters());
    Wq = Wq.add(delta.get(0).add(regSneak.get(0)).multiply(etaNegate));
    Wk = Wk.add(delta.get(1).add(regSneak.get(1)).multiply(etaNegate));
    Wv = Wv.add(delta.get(2).add(regSneak.get(2)).multiply(etaNegate));
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("SelfAttentionLayer", d_model, d_k, causal, netRegularization);
  }
}
