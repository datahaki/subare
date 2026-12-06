// code by jph
package ch.alpine.subnet.lay;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import ch.alpine.subnet.lay.emb.IdentityLayer;

class NetChainTest {
  @Test
  void test() {
    NetLayer netLayer = NetChain.join(IdentityLayer.INSTANCE);
    assertEquals(netLayer, IdentityLayer.INSTANCE);
  }
}
