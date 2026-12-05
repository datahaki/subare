// code by jph
package ch.alpine.subnet.lay.att;

import java.io.Serializable;
import java.util.List;
import java.util.function.Function;
import java.util.random.RandomGenerator;

import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.subnet.reg.L2Regularization;
import ch.alpine.subnet.reg.NetRegularization;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Slash;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Unprotect;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Transpose;
import ch.alpine.tensor.ext.Cache;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.lie.rot.AngleVector;
import ch.alpine.tensor.mat.MatrixDotTranspose;
import ch.alpine.tensor.nrm.SoftmaxVector;
import ch.alpine.tensor.num.Pi;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.sca.pow.Power;
import ch.alpine.tensor.sca.pow.Sqrt;

public class RopeSelfAttentionLayer implements TrainableNetLayer, Serializable {
  private static final Scalar _0 = RealScalar.of(0.0);
  private static final Scalar NEG_INF = RealScalar.of(-1e9);

  record StepCache(Tensor x, Tensor q, Tensor k, Tensor qRot, Tensor kRot, Tensor v, Tensor p, Tensor pv) {
  }

  public static RopeSelfAttentionLayer of(int d_model, int d_k, boolean causal) {
    return new RopeSelfAttentionLayer(d_model, d_k, causal, 10000.0);
  }

  public static RopeSelfAttentionLayer of(int d_model, int d_k, boolean causal, double base) {
    return new RopeSelfAttentionLayer(d_model, d_k, causal, base);
  }

  private final int d_model;
  private final int d_k;
  private final boolean causal;
  private final double base;
  private final Scalar scale;
  private final Cache<Integer, Tensor> cosSinCache;
  public NetRegularization netRegularization = new L2Regularization(RealScalar.of(0.001));
  private Tensor Wq;
  private Tensor Wk;
  private Tensor Wv;
  private transient List<StepCache> caches;
  private transient Tensor gWq;
  private transient Tensor gWk;
  private transient Tensor gWv;

  protected RopeSelfAttentionLayer(int d_model, int d_k, boolean causal, double base) {
    if (d_k % 2 != 0)
      throw new IllegalArgumentException("d_k must be even for RoPE: " + d_k);
    this.d_model = d_model;
    this.d_k = d_k;
    this.causal = causal;
    this.base = base;
    this.scale = Sqrt.FUNCTION.apply(DoubleScalar.of(d_k)).reciprocal();
    this.cosSinCache = Cache.of((Function<Integer, Tensor> & Serializable) this::computeCosSin, 64);
    List<Integer> dims = List.of(d_model, d_k);
    Wq = ConstantArray.of(DoubleScalar.INDETERMINATE, dims);
    Wk = ConstantArray.of(DoubleScalar.INDETERMINATE, dims);
    Wv = ConstantArray.of(DoubleScalar.INDETERMINATE, dims);
  }

  private Tensor computeCosSin(int tLen) {
    int half = d_k / 2;
    Scalar baseScalar = RealScalar.of(base);
    Tensor invFreqs = Tensors.reserve(half);
    for (int m = 0; m < half; ++m) {
      Scalar exponent = RealScalar.of((-2.0 * m) / d_k);
      invFreqs.append(Power.of(baseScalar, exponent).divide(Pi.TWO));
    }
    Tensor table = Tensors.reserve(tLen);
    for (int pos = 0; pos < tLen; ++pos) {
      Scalar posScalar = RealScalar.of(pos);
      Tensor row = Tensors.reserve(half);
      for (int m = 0; m < half; ++m)
        row.append(AngleVector.turns(posScalar.multiply(invFreqs.Get(m))));
      table.append(row);
    }
    return table;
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
    Tensor cosSin = cosSinCache.apply(tLen);
    Tensor q = x.dot(Wq);
    Tensor k = x.dot(Wk);
    Tensor v = x.dot(Wv);
    Tensor qRot = applyRope(q, cosSin, false);
    Tensor kRot = applyRope(k, cosSin, false);
    Tensor scores = MatrixDotTranspose.of(qRot, kRot).multiply(scale);
    if (causal)
      for (int i = 0; i < tLen; ++i)
        for (int j = i + 1; j < tLen; ++j)
          scores.set(NEG_INF, i, j);
    Tensor p = Slash.of(scores, SoftmaxVector::of);
    return new StepCache(x, q, k, qRot, kRot, v, p, p.dot(v));
  }

  private Tensor backSingle(Tensor gradOutput, StepCache cache) {
    int tLen = cache.x().length();
    Tensor cosSin = cosSinCache.apply(tLen);
    Tensor dP = MatrixDotTranspose.of(gradOutput, cache.v());
    Tensor dV = Transpose.of(cache.p()).dot(gradOutput);
    Tensor dS = Array.same(_0, List.of(tLen, tLen));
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
    Tensor dQ = applyRope(dQRot, cosSin, true);
    Tensor dK = applyRope(dKRot, cosSin, true);
    Tensor xT = Transpose.of(cache.x());
    gWq = gWq.add(xT.dot(dQ));
    gWk = gWk.add(xT.dot(dK));
    gWv = gWv.add(xT.dot(dV));
    return MatrixDotTranspose.of(dQ, Wq) //
        .add(MatrixDotTranspose.of(dK, Wk)) //
        .add(MatrixDotTranspose.of(dV, Wv));
  }

  private void resetGradients() {
    List<Integer> dims = List.of(d_model, d_k);
    gWq = Array.same(_0, dims);
    gWk = Array.same(_0, dims);
    gWv = Array.same(_0, dims);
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
    return Slash.of(this::backSingle, gradOutput, caches);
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
    return Unprotect.byRef(Wq, Wk, Wv);
  }

  @Override
  public final Scalar reg_loss(boolean weightDecay) {
    return netRegularization.penalty(weightDecay, parameters());
  }

  @Override
  public Tensor gradient(boolean decayInLoss) {
    Tensor regGrad = netRegularization.gradient(decayInLoss, parameters());
    return Unprotect.byRef( //
        gWq.add(regGrad.ref(0)), //
        gWk.add(regGrad.ref(1)), //
        gWv.add(regGrad.ref(2)));
  }

  @Override
  public void step(boolean decayInLoss, Tensor delta, Scalar eta) {
    Scalar etaNegate = eta.negate();
    Tensor regSneak = netRegularization.sneakDecay(decayInLoss, parameters());
    Wq = Wq.add(delta.ref(0).add(regSneak.ref(0)).multiply(etaNegate));
    Wk = Wk.add(delta.ref(1).add(regSneak.ref(1)).multiply(etaNegate));
    Wv = Wv.add(delta.ref(2).add(regSneak.ref(2)).multiply(etaNegate));
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("RopeSelfAttentionLayer", d_model, d_k, causal, netRegularization);
  }
}
