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
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.mat.MatrixDotTranspose;
import ch.alpine.tensor.nrm.SoftmaxVector;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.sca.pow.Sqrt;

public class MultiHeadSelfAttentionLayer implements TrainableNetLayer, Serializable {
  private static final Scalar _0 = RealScalar.of(0.0);
  private static final Scalar NEG_INF = RealScalar.of(-1e9);

  record HeadCache(Tensor q, Tensor k, Tensor v, Tensor p, Tensor pv) {
  }

  record StepCache(Tensor x, List<HeadCache> heads, Tensor concat) {
  }

  public static MultiHeadSelfAttentionLayer of(int d_model, int numHeads, int d_head, boolean causal) {
    return new MultiHeadSelfAttentionLayer(d_model, numHeads, d_head, causal);
  }

  private final int d_model;
  private final int numHeads;
  private final int d_head;
  private final boolean causal;
  private final Scalar scale;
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

  protected MultiHeadSelfAttentionLayer(int d_model, int numHeads, int d_head, boolean causal) {
    this.d_model = d_model;
    this.numHeads = numHeads;
    this.d_head = d_head;
    this.causal = causal;
    this.scale = Sqrt.FUNCTION.apply(DoubleScalar.of(d_head)).reciprocal();
    List<Integer> qkvDims = List.of(numHeads, d_model, d_head);
    Wq = ConstantArray.of(DoubleScalar.INDETERMINATE, qkvDims);
    Wk = ConstantArray.of(DoubleScalar.INDETERMINATE, qkvDims);
    Wv = ConstantArray.of(DoubleScalar.INDETERMINATE, qkvDims);
    Wo = ConstantArray.of(DoubleScalar.INDETERMINATE, List.of(numHeads * d_head, d_model));
  }

  private StepCache attendSingle(Tensor x) {
    int tLen = x.length();
    List<HeadCache> headCaches = new ArrayList<>(numHeads);
    List<Tensor> pvs = new ArrayList<>(numHeads);
    for (int h = 0; h < numHeads; ++h) {
      Tensor q = x.dot(Wq.ref(h));
      Tensor k = x.dot(Wk.ref(h));
      Tensor v = x.dot(Wv.ref(h));
      Tensor scores = MatrixDotTranspose.of(q, k).multiply(scale);
      if (causal)
        for (int i = 0; i < tLen; ++i)
          for (int j = i + 1; j < tLen; ++j)
            scores.set(NEG_INF, i, j);
      Tensor p = TensorMap.of(SoftmaxVector::of, scores);
      Tensor pv = p.dot(v);
      headCaches.add(new HeadCache(q, k, v, p, pv));
      pvs.add(pv);
    }
    Tensor concat = pvs.get(0);
    for (int h = 1; h < numHeads; ++h)
      concat = Join.of(1, concat, pvs.get(h));
    return new StepCache(x, headCaches, concat);
  }

  private Tensor backSingle(Tensor gradOutput, StepCache cache) {
    int tLen = cache.x().length();
    gWo = gWo.add(Transpose.of(cache.concat()).dot(gradOutput));
    Tensor dConcat = MatrixDotTranspose.of(gradOutput, Wo);
    Tensor dX = Array.same(_0, List.of(tLen, d_model));
    Tensor xT = Transpose.of(cache.x());
    for (int h = 0; h < numHeads; ++h) {
      HeadCache hc = cache.heads().get(h);
      int start = h * d_head;
      int end = start + d_head;
      Tensor dPv = Tensor.of(IntStream.range(0, tLen).mapToObj(i -> dConcat.get(i).extract(start, end)), tLen);
      Tensor dP = MatrixDotTranspose.of(dPv, hc.v());
      Tensor dV = Transpose.of(hc.p()).dot(dPv);
      Tensor dS = Array.same(_0, List.of(tLen, tLen));
      for (int i = 0; i < tLen; ++i) {
        Tensor pRow = hc.p().ref(i);
        Tensor dpRow = dP.ref(i);
        Scalar dotPdp = (Scalar) pRow.dot(dpRow);
        for (int j = 0; j < tLen; ++j)
          if (!causal || j <= i)
            dS.set(pRow.Get(j).multiply(dpRow.Get(j).subtract(dotPdp)), i, j);
      }
      Tensor scaledDs = dS.multiply(scale);
      Tensor dQ = scaledDs.dot(hc.k());
      Tensor dK = Transpose.of(scaledDs).dot(hc.q());
      gWq.set(gWq.ref(h).add(xT.dot(dQ)), h);
      gWk.set(gWk.ref(h).add(xT.dot(dK)), h);
      gWv.set(gWv.ref(h).add(xT.dot(dV)), h);
      dX = dX.add(MatrixDotTranspose.of(dQ, Wq.ref(h))) //
          .add(MatrixDotTranspose.of(dK, Wk.ref(h))) //
          .add(MatrixDotTranspose.of(dV, Wv.ref(h)));
    }
    return dX;
  }

  private void resetGradients() {
    List<Integer> qkvDims = List.of(numHeads, d_model, d_head);
    gWq = Array.same(_0, qkvDims);
    gWk = Array.same(_0, qkvDims);
    gWv = Array.same(_0, qkvDims);
    gWo = Array.same(_0, List.of(numHeads * d_head, d_model));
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
    List<Integer> qkvDims = List.of(numHeads, d_model, d_head);
    Wq = RandomVariate.of(distribution, randomGenerator, qkvDims);
    Wk = RandomVariate.of(distribution, randomGenerator, qkvDims);
    Wv = RandomVariate.of(distribution, randomGenerator, qkvDims);
    Scalar oSigma = Sqrt.FUNCTION.apply(RealScalar.of(2.0 / (numHeads * d_head)));
    Wo = RandomVariate.of(NormalDistribution.of(oSigma.zero(), oSigma), randomGenerator, List.of(numHeads * d_head, d_model));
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
    Wq = Wq.add(delta.ref(0).add(regSneak.ref(0)).multiply(etaNegate));
    Wk = Wk.add(delta.ref(1).add(regSneak.ref(1)).multiply(etaNegate));
    Wv = Wv.add(delta.ref(2).add(regSneak.ref(2)).multiply(etaNegate));
    Wo = Wo.add(delta.ref(3).add(regSneak.ref(3)).multiply(etaNegate));
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("MultiHeadSelfAttention", d_model, numHeads, d_head, causal, netRegularization);
  }
}
