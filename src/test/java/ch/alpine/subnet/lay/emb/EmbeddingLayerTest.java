// code by jph
package ch.alpine.subnet.lay.emb;

import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.lay.NetLayers;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensors;

class EmbeddingLayerTest {
  @Test
  void test() {
    EmbeddingLayer singleEmbeddingLayer = new EmbeddingLayer(3, 2);
    NetLayers.initialize(singleEmbeddingLayer);
    assertThrows(Exception.class, () -> singleEmbeddingLayer.forward(Tensors.vector(3)));
    singleEmbeddingLayer.forward(RealScalar.ONE);
    singleEmbeddingLayer.back(Tensors.vector(.1, .2));
  }

  @Test
  void testBatch() {
    EmbeddingLayer singleEmbeddingLayer = new EmbeddingLayer(3, 2);
    NetLayers.initialize(singleEmbeddingLayer);
    singleEmbeddingLayer.forwardBatch(Tensors.fromString("{1,0}"));
    singleEmbeddingLayer.backBatch(Tensors.fromString("{{.2,.3},{.1,.4}}"));
  }
}
