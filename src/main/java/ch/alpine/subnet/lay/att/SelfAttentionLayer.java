// code by gemini
package ch.alpine.subnet.lay.att;

import java.util.List;
import java.util.random.RandomGenerator;

import ch.alpine.subnet.lay.AbstractTrainableNetLayer;
import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.TensorZip;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Transpose;
import ch.alpine.tensor.ext.Cache;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.mat.MatrixDotTranspose;
import ch.alpine.tensor.nrm.SoftmaxVector;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.sca.pow.Sqrt;

public class SelfAttentionLayer extends AbstractTrainableNetLayer {
  private static final Scalar NEG_INF = RealScalar.of(-1e9);

  private record StepCache(Tensor x, Tensor q, Tensor k, Tensor qRot, Tensor kRot, Tensor v, Tensor p, Tensor pv) {
  }

  public static TrainableNetLayer of(int d_model, int d_k, boolean causal, boolean rope) {
    return new SelfAttentionLayer(d_model, d_k, causal, rope, 10000.0);
  }

  public static TrainableNetLayer of(int d_model, int d_k, boolean causal, boolean rope, double base) {
    return new SelfAttentionLayer(d_model, d_k, causal, rope, base);
  }

  private final int d_model;
  private final int d_k;
  private final boolean causal;
  private final boolean rope;
  private final Scalar scale;
  private final Cache<Integer, Tensor> cosSinCache;
  private Tensor Wq;
  private Tensor Wk;
  private Tensor Wv;
  private transient List<StepCache> caches;
  private transient Tensor gWq;
  private transient Tensor gWk;
  private transient Tensor gWv;

  private SelfAttentionLayer(int d_model, int d_k, boolean causal, boolean rope, double base) {
    if (rope && d_k % 2 != 0)
      throw new IllegalArgumentException("d_k must be even for RoPE: " + d_k);
    this.d_model = d_model;
    this.d_k = d_k;
    this.causal = causal;
    this.rope = rope;
    this.scale = Sqrt.FUNCTION.apply(DoubleScalar.of(d_k)).reciprocal();
    this.cosSinCache = rope ? Cache.of(new CosSinTable(d_k, base), 64) : null;
    List<Integer> dims = List.of(d_model, d_k);
    Wq = ConstantArray.of(DoubleScalar.INDETERMINATE, dims);
    Wk = ConstantArray.of(DoubleScalar.INDETERMINATE, dims);
    Wv = ConstantArray.of(DoubleScalar.INDETERMINATE, dims);
  }

  private Tensor applyRope(Tensor qk, Tensor cosSin, boolean transpose) {
    int tLen = qk.length();
    int half = d_k / 2;
    Tensor out = Tensors.reserve(tLen);
    for (int pos = 0; pos < tLen; ++pos) {
      Tensor vec = qk.ref(pos);
      Tensor csRow = cosSin.ref(pos);
      Tensor rot = Tensors.reserve(d_k);
      for (int m = 0; m < half; ++m) {
        Scalar a = vec.Get(2 * m);
        Scalar b = vec.Get(2 * m + 1);
        Scalar c = csRow.Get(m, 0);
        Scalar s = csRow.Get(m, 1);
        if (!transpose) {
          rot.append(a.multiply(c).subtract(b.multiply(s)));
          rot.append(a.multiply(s).add(b.multiply(c)));
        } else {
          rot.append(a.multiply(c).add(b.multiply(s)));
          rot.append(b.multiply(c).subtract(a.multiply(s)));
        }
      }
      out.append(rot);
    }
    return out;
  }

  private StepCache attendSingle(Tensor x) {
    int tLen = x.length();
    Tensor q = x.dot(Wq);
    Tensor k = x.dot(Wk);
    Tensor v = x.dot(Wv);
    Tensor qRot = q;
    Tensor kRot = k;
    if (rope) {
      Tensor cosSin = cosSinCache.apply(tLen);
      qRot = applyRope(q, cosSin, false);
      kRot = applyRope(k, cosSin, false);
    }
    Tensor scores = MatrixDotTranspose.of(qRot, kRot).multiply(scale);
    if (causal)
      for (int i = 0; i < tLen; ++i)
        for (int j = i + 1; j < tLen; ++j)
          scores.set(NEG_INF, i, j);
    Tensor p = TensorMap.of(SoftmaxVector::of, scores);
    return new StepCache(x, q, k, qRot, kRot, v, p, p.dot(v));
  }

  private Tensor backSingle(Tensor gradOutput, StepCache cache) {
    int tLen = cache.x().length();
    Tensor dP = MatrixDotTranspose.of(gradOutput, cache.v());
    Tensor dV = Transpose.of(cache.p()).dot(gradOutput);
    Tensor dS = Array.numericZeros(tLen, tLen);
    for (int i = 0; i < tLen; ++i) {
      Tensor pRow = cache.p().ref(i);
      Tensor dpRow = dP.ref(i);
      Scalar dotPdp = (Scalar) pRow.dot(dpRow);
      for (int j = 0; j < tLen; ++j)
        if (!causal || j <= i)
          dS.set(pRow.Get(j).multiply(dpRow.Get(j).subtract(dotPdp)), i, j);
    }
    Tensor scaledDs = dS.multiply(scale);
    Tensor dQRot = scaledDs.dot(cache.kRot());
    Tensor dKRot = Transpose.of(scaledDs).dot(cache.qRot());
    Tensor dQ = dQRot;
    Tensor dK = dKRot;
    if (rope) {
      Tensor cosSin = cosSinCache.apply(tLen);
      dQ = applyRope(dQRot, cosSin, true);
      dK = applyRope(dKRot, cosSin, true);
    }
    Tensor xT = Transpose.of(cache.x());
    gWq = gWq.add(xT.dot(dQ));
    gWk = gWk.add(xT.dot(dK));
    gWv = gWv.add(xT.dot(dV));
    Tensor dQTWq = MatrixDotTranspose.of(dQ, Wq);
    Tensor dKTWk = MatrixDotTranspose.of(dK, Wk);
    Tensor dVTWv = MatrixDotTranspose.of(dV, Wv);
    return dQTWq.add(dKTWk).add(dVTWv);
  }

  private void resetGradients() {
    List<Integer> dims = List.of(d_model, d_k);
    gWq = Array.numericZeros(dims);
    gWk = Array.numericZeros(dims);
    gWv = Array.numericZeros(dims);
  }

  @Override
  public Tensor forward(Tensor x) {
    StepCache stepCache = attendSingle(x);
    caches = List.of(stepCache);
    return stepCache.pv;
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    caches = X.stream().map(this::attendSingle).toList();
    return Tensor.of(caches.stream().map(StepCache::pv), caches.size());
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    resetGradients();
    return backSingle(gradOutput, caches.get(0));
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    resetGradients();
    return TensorZip.of(this::backSingle, gradOutput, caches);
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    Scalar sigma = Sqrt.FUNCTION.apply(RealScalar.of(2.0 / d_model));
    Distribution distribution = NormalDistribution.of(sigma.zero(), sigma);
    List<Integer> dims = List.of(d_model, d_k);
    Wq = RandomVariate.of(distribution, randomGenerator, dims);
    Wk = RandomVariate.of(distribution, randomGenerator, dims);
    Wv = RandomVariate.of(distribution, randomGenerator, dims);
  }

  @Override
  public Tensor parameters() {
    return Tensors.byRef(Wq, Wk, Wv);
  }

  @Override
  public Tensor gradient(boolean decayInLoss) {
    Tensor regGrad = netRegularization.gradient(decayInLoss, parameters());
    return Tensors.byRef( //
        gWq.add(regGrad.ref(0)), //
        gWk.add(regGrad.ref(1)), //
        gWv.add(regGrad.ref(2)));
  }

  @Override
  public void step(Tensor delta, boolean decayInLoss, Scalar eta) {
    Tensor W = parameters();
    Tensor dW = netRegularization.addSneakDecay(delta, decayInLoss, W);
    W = W.add(dW.multiply(eta.negate()));
    // ---
    Wq = W.ref(0);
    Wk = W.ref(1);
    Wv = W.ref(2);
  }

  @Override
  public String toString() {
    StringBuilder stringBuilder = new StringBuilder();
    stringBuilder.append(d_k);
    if (causal)
      stringBuilder.append(", causal");
    if (rope)
      stringBuilder.append(", rope");
    return MathematicaFormat.concise("SelfAttentionLayer", d_model, stringBuilder, netRegularization);
  }
}
