// code by gemini
package ch.alpine.subnet.lay.att;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.subnet.reg.L2Regularization;
import ch.alpine.subnet.reg.NetRegularization;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.TensorZip;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.alg.Transpose;
import ch.alpine.tensor.ext.Cache;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.mat.MatrixDotTranspose;
import ch.alpine.tensor.nrm.SoftmaxVector;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.sca.pow.Sqrt;

public class RopeGroupedQueryAttentionLayer implements TrainableNetLayer, Serializable {
  private static final Scalar _0 = RealScalar.of(0.0);
  private static final Scalar NEG_INF = RealScalar.of(-1e9);

  record KvCache(Tensor k, Tensor kRot, Tensor v) {
  }

  record QueryHeadCache(Tensor q, Tensor qRot, Tensor p, Tensor pv) {
  }

  record StepCache(Tensor x, List<KvCache> kvs, List<QueryHeadCache> qHeads, Tensor concat) {
  }

  public static RopeGroupedQueryAttentionLayer of(int d_model, int numQueryHeads, int numKvHeads, int d_head, boolean causal) {
    return new RopeGroupedQueryAttentionLayer(d_model, numQueryHeads, numKvHeads, d_head, causal, 10000.0);
  }

  public static RopeGroupedQueryAttentionLayer of(int d_model, int numQueryHeads, int numKvHeads, int d_head, boolean causal, double base) {
    return new RopeGroupedQueryAttentionLayer(d_model, numQueryHeads, numKvHeads, d_head, causal, base);
  }

  private final int d_model;
  private final int numQueryHeads;
  private final int numKvHeads;
  private final int groupSize;
  private final int d_head;
  private final boolean causal;
  private final Scalar scale;
  private final Cache<Integer, Tensor> cosSinCache;
  public NetRegularization netRegularization = new L2Regularization(RealScalar.of(0.001));
  private Tensor Wq;
  private Tensor Wk;
  private Tensor Wv;
  private Tensor Wo;
  private transient List<StepCache> caches;
  private transient Tensor gWq;
  private transient Tensor gWk;
  private transient Tensor gWv;
  private transient Tensor gWo;

  protected RopeGroupedQueryAttentionLayer(int d_model, int numQueryHeads, int numKvHeads, int d_head, boolean causal, double base) {
    if (d_head % 2 != 0)
      throw new IllegalArgumentException("d_head must be even for RoPE: " + d_head);
    if (numKvHeads <= 0 || numQueryHeads % numKvHeads != 0)
      throw new IllegalArgumentException("numQueryHeads must be a positive multiple of numKvHeads: " + numQueryHeads + " vs " + numKvHeads);
    this.d_model = d_model;
    this.numQueryHeads = numQueryHeads;
    this.numKvHeads = numKvHeads;
    this.groupSize = numQueryHeads / numKvHeads;
    this.d_head = d_head;
    this.causal = causal;
    this.scale = Sqrt.FUNCTION.apply(DoubleScalar.of(d_head)).reciprocal();
    this.cosSinCache = Cache.of(new CosSinTable(d_head, base), 64);
    Wq = ConstantArray.of(DoubleScalar.INDETERMINATE, List.of(numQueryHeads, d_model, d_head));
    Wk = ConstantArray.of(DoubleScalar.INDETERMINATE, List.of(numKvHeads, d_model, d_head));
    Wv = ConstantArray.of(DoubleScalar.INDETERMINATE, List.of(numKvHeads, d_model, d_head));
    Wo = ConstantArray.of(DoubleScalar.INDETERMINATE, List.of(numQueryHeads * d_head, d_model));
  }

  private Tensor applyRope(Tensor qk, Tensor cosSin, boolean transpose) {
    int tLen = qk.length();
    int half = d_head / 2;
    Tensor out = Tensors.reserve(tLen);
    for (int pos = 0; pos < tLen; ++pos) {
      Tensor vec = qk.ref(pos);
      Tensor csRow = cosSin.ref(pos);
      Tensor rot = Tensors.reserve(d_head);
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

  private void applyCausalMask(Tensor scores, int tLen) {
    if (!causal)
      return;
    for (int i = 0; i < tLen; ++i)
      for (int j = i + 1; j < tLen; ++j)
        scores.set(NEG_INF, i, j);
  }

  private Tensor softmaxBackward(Tensor probs, Tensor dProbs, int tLen) {
    Tensor dS = Array.same(_0, List.of(tLen, tLen));
    for (int i = 0; i < tLen; ++i) {
      Tensor pRow = probs.ref(i);
      Tensor dpRow = dProbs.ref(i);
      Scalar dotPdp = (Scalar) pRow.dot(dpRow);
      for (int j = 0; j < tLen; ++j)
        if (!causal || j <= i)
          dS.set(pRow.Get(j).multiply(dpRow.Get(j).subtract(dotPdp)), i, j);
    }
    return dS;
  }

  private List<Tensor> zeroSliceList(int count, int tLen) {
    List<Tensor> list = new ArrayList<>(count);
    List<Integer> shape = List.of(tLen, d_head);
    for (int i = 0; i < count; ++i)
      list.add(Array.same(_0, shape));
    return list;
  }

  private static Tensor concatHeads(List<Tensor> parts) {
    Tensor out = parts.get(0);
    for (int i = 1; i < parts.size(); ++i)
      out = Join.of(1, out, parts.get(i));
    return out;
  }

  private StepCache attendSingle(Tensor x) {
    int tLen = x.length();
    Tensor cosSin = cosSinCache.apply(tLen);
    List<KvCache> kvCaches = new ArrayList<>(numKvHeads);
    for (int kv = 0; kv < numKvHeads; ++kv) {
      Tensor k = x.dot(Wk.ref(kv));
      Tensor v = x.dot(Wv.ref(kv));
      kvCaches.add(new KvCache(k, applyRope(k, cosSin, false), v));
    }
    List<QueryHeadCache> qHeadCaches = new ArrayList<>(numQueryHeads);
    List<Tensor> pvs = new ArrayList<>(numQueryHeads);
    for (int qh = 0; qh < numQueryHeads; ++qh) {
      KvCache kvc = kvCaches.get(qh / groupSize);
      Tensor q = x.dot(Wq.ref(qh));
      Tensor qRot = applyRope(q, cosSin, false);
      Tensor scores = MatrixDotTranspose.of(qRot, kvc.kRot()).multiply(scale);
      applyCausalMask(scores, tLen);
      Tensor p = TensorMap.of(SoftmaxVector::of, scores);
      Tensor pv = p.dot(kvc.v());
      qHeadCaches.add(new QueryHeadCache(q, qRot, p, pv));
      pvs.add(pv);
    }
    return new StepCache(x, kvCaches, qHeadCaches, concatHeads(pvs));
  }

  private Tensor backSingle(Tensor gradOutput, StepCache cache) {
    int tLen = cache.x().length();
    Tensor cosSin = cosSinCache.apply(tLen);
    gWo = gWo.add(Transpose.of(cache.concat()).dot(gradOutput));
    Tensor dConcat = MatrixDotTranspose.of(gradOutput, Wo);
    Tensor dX = Array.same(_0, List.of(tLen, d_model));
    Tensor xT = Transpose.of(cache.x());
    List<Tensor> dKByKv = zeroSliceList(numKvHeads, tLen);
    List<Tensor> dVByKv = zeroSliceList(numKvHeads, tLen);
    for (int qh = 0; qh < numQueryHeads; ++qh) {
      int kvIdx = qh / groupSize;
      QueryHeadCache qhc = cache.qHeads().get(qh);
      KvCache kvc = cache.kvs().get(kvIdx);
      int start = qh * d_head;
      Tensor dPv = Tensor.of(IntStream.range(0, tLen).mapToObj(i -> dConcat.get(i).extract(start, start + d_head)), tLen);
      Tensor dP = MatrixDotTranspose.of(dPv, kvc.v());
      Tensor dV = Transpose.of(qhc.p()).dot(dPv);
      Tensor scaledDs = softmaxBackward(qhc.p(), dP, tLen).multiply(scale);
      Tensor dQ = applyRope(scaledDs.dot(kvc.kRot()), cosSin, true);
      Tensor dK = applyRope(Transpose.of(scaledDs).dot(qhc.qRot()), cosSin, true);
      gWq.set(gWq.ref(qh).add(xT.dot(dQ)), qh);
      dX = dX.add(MatrixDotTranspose.of(dQ, Wq.ref(qh)));
      dKByKv.set(kvIdx, dKByKv.get(kvIdx).add(dK));
      dVByKv.set(kvIdx, dVByKv.get(kvIdx).add(dV));
    }
    for (int kv = 0; kv < numKvHeads; ++kv) {
      Tensor dKTotal = dKByKv.get(kv);
      Tensor dVTotal = dVByKv.get(kv);
      gWk.set(gWk.ref(kv).add(xT.dot(dKTotal)), kv);
      gWv.set(gWv.ref(kv).add(xT.dot(dVTotal)), kv);
      dX = dX.add(MatrixDotTranspose.of(dKTotal, Wk.ref(kv))) //
          .add(MatrixDotTranspose.of(dVTotal, Wv.ref(kv)));
    }
    return dX;
  }

  private void resetGradients() {
    gWq = Array.same(_0, List.of(numQueryHeads, d_model, d_head));
    gWk = Array.same(_0, List.of(numKvHeads, d_model, d_head));
    gWv = Array.same(_0, List.of(numKvHeads, d_model, d_head));
    gWo = Array.same(_0, List.of(numQueryHeads * d_head, d_model));
  }

  private static Tensor updateWeight(Tensor w, Tensor delta, Tensor sneak, Scalar etaNegate) {
    return w.add(delta.add(sneak).multiply(etaNegate));
  }

  @Override
  public Tensor forward(Tensor x) {
    StepCache stepCache = attendSingle(x);
    caches = List.of(stepCache);
    return stepCache.concat().dot(Wo);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    int length = X.length();
    caches = X.stream() //
        .map(this::attendSingle) //
        .collect(Collectors.toCollection(() -> new ArrayList<>(length)));
    return TensorMap.of(stepCache -> stepCache.concat().dot(Wo), caches, length);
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
  public Stream<NetLayer> nested() {
    return Stream.empty();
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    Scalar sigma = Sqrt.FUNCTION.apply(RealScalar.of(2.0 / d_model));
    Distribution distribution = NormalDistribution.of(sigma.zero(), sigma);
    Wq = RandomVariate.of(distribution, randomGenerator, List.of(numQueryHeads, d_model, d_head));
    Wk = RandomVariate.of(distribution, randomGenerator, List.of(numKvHeads, d_model, d_head));
    Wv = RandomVariate.of(distribution, randomGenerator, List.of(numKvHeads, d_model, d_head));
    Scalar oSigma = Sqrt.FUNCTION.apply(RealScalar.of(2.0 / (numQueryHeads * d_head)));
    Wo = RandomVariate.of(NormalDistribution.of(oSigma.zero(), oSigma), randomGenerator, List.of(numQueryHeads * d_head, d_model));
  }

  @Override
  public Tensor parameters() {
    return Tensors.byRef(Wq, Wk, Wv, Wo);
  }

  @Override
  public final Scalar reg_loss(boolean weightDecay) {
    return netRegularization.penalty(weightDecay, parameters());
  }

  @Override
  public Tensor gradient(boolean decayInLoss) {
    Tensor regGrad = netRegularization.gradient(decayInLoss, parameters());
    return Tensors.byRef( //
        gWq.add(regGrad.ref(0)), //
        gWk.add(regGrad.ref(1)), //
        gWv.add(regGrad.ref(2)), //
        gWo.add(regGrad.ref(3)));
  }

  @Override
  public void step(boolean decayInLoss, Tensor delta, Scalar eta) {
    Scalar etaNegate = eta.negate();
    Tensor regSneak = netRegularization.sneakDecay(decayInLoss, parameters());
    Wq = updateWeight(Wq, delta.ref(0), regSneak.ref(0), etaNegate);
    Wk = updateWeight(Wk, delta.ref(1), regSneak.ref(1), etaNegate);
    Wv = updateWeight(Wv, delta.ref(2), regSneak.ref(2), etaNegate);
    Wo = updateWeight(Wo, delta.ref(3), regSneak.ref(3), etaNegate);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("RopeGroupedQueryAttention", d_model, numQueryHeads, numKvHeads, d_head, causal, netRegularization);
  }
}
