/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf.ast;

import ai.rapids.cudf.DType;

import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

/**
 * A libcudf JIT LTO UDF call expression (`cudf::ast::jit::call`).
 */
public final class JitUdfOperation extends AstExpression {
  private final String symbol;
  private final byte[] symbolBytes;
  private final DType outputType;
  private final DType[] inputTypes;
  private final AstExpression[] inputs;

  public JitUdfOperation(
      String symbol,
      DType outputType,
      DType[] inputTypes,
      AstExpression... inputs) {
    this.symbol = Objects.requireNonNull(symbol, "symbol is null");
    this.symbolBytes = symbol.getBytes(StandardCharsets.UTF_8);
    this.outputType = Objects.requireNonNull(outputType, "outputType is null");
    this.inputTypes = Objects.requireNonNull(inputTypes, "inputTypes is null").clone();
    this.inputs = Objects.requireNonNull(inputs, "inputs is null").clone();
    if (this.inputTypes.length != this.inputs.length) {
      throw new IllegalArgumentException("inputTypes and inputs must have the same length");
    }
  }

  private static int serializedDTypeSize(DType dt) {
    return dt.isDecimalType() ? (Byte.BYTES + Integer.BYTES) : Byte.BYTES;
  }

  private static void serializeDType(ByteBuffer bb, DType dt) {
    bb.put(AstUtils.checkByte(dt.getTypeId().getNativeId()));
    if (dt.isDecimalType()) {
      bb.putInt(dt.getScale());
    }
  }

  @Override
  int getSerializedSize() {
    int size = ExpressionType.JIT_UDF_EXPRESSION.getSerializedSize() +
        Integer.BYTES + symbolBytes.length +
        serializedDTypeSize(outputType) +
        Byte.BYTES;
    for (int i = 0; i < inputs.length; i++) {
      size += serializedDTypeSize(inputTypes[i]);
      size += inputs[i].getSerializedSize();
    }
    return size;
  }

  @Override
  void serialize(ByteBuffer bb) {
    ExpressionType.JIT_UDF_EXPRESSION.serialize(bb);
    bb.putInt(symbolBytes.length);
    bb.put(symbolBytes);
    serializeDType(bb, outputType);
    bb.put(AstUtils.checkByte(inputs.length));
    for (int i = 0; i < inputs.length; i++) {
      serializeDType(bb, inputTypes[i]);
      inputs[i].serialize(bb);
    }
  }

  @Override
  public String toString() {
    StringBuilder sb = new StringBuilder(symbol).append("(");
    for (int i = 0; i < inputs.length; i++) {
      if (i > 0) sb.append(", ");
      sb.append(inputs[i]);
    }
    return sb.append(")").toString();
  }
}
