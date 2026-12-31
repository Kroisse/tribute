# Wasm Backend

> 이 문서는 TrunkIR의 `wasm`, `wasm_gc` dialect와 그 IR을 WebAssembly binary로
> 내보내는 `trunk-ir-wasm-backend`의 계약을 정의한다.

## Overview

`wasm`, `wasm_gc` dialect와 `trunk-ir-wasm-backend`는 언어와 독립된 TrunkIR
구성요소다. `trunk-ir`의 dialect만 입력으로 받으며 Tribute dialect를 알지 못한다.
Tribute의 target은 native이고([design.md](design.md#target-전략)), Tribute dialect를
이 문서의 dialect로 낮추는 계약은 없다. 이 문서는 다음을 정한다.

1. **Wasm dialect의 형태**: 구조적 제어, 호출, 결과와 stack에 놓이는 값의 규칙
2. **`trunk-ir` dialect의 lowering**: `func`, `arith`, `scf`를 `wasm.*`로 낮추는
   pass의 계약
3. **Emission 경계**: emitter가 받는 IR의 조건과 WasmGC 타입 index의 결정

`trunk-ir`의 target-independent dialect는 Wasm에 종속되지 않는다. WasmGC 타입
정의와 index는 `wasm_gc` dialect와 backend가 다룬다.

---

## 크레이트 구조

```text
trunk-ir/
├── dialect/
│   ├── wasm.rs           # wasm ops (struct_new, array_new, call, ...)
│   ├── wasm_gc.rs        # index를 받기 전의 typed WasmGC ops와 structural 타입
│   └── ...               # target-independent dialects

trunk-ir-wasm-backend/    # trunk-ir만 의존
├── translate.rs          # IR → WebAssembly binary entrypoint
├── emit.rs               # instruction/function/module emission
├── gc_types.rs           # builtin WasmGC type index layout
├── emit/gc_types_collection.rs
│                         # wasm.* ops에서 타입 정보 수집
├── passes/func_to_wasm.rs
├── passes/arith_to_wasm.rs
├── passes/scf_to_wasm.rs
└── ...
```

---

## Lowering 경로

`trunk-ir-wasm-backend`의 pass는 `func`, `arith`, `scf` operation을 `wasm.*`로
낮춘다. 다른 dialect의 값과 object를 `wasm.*`와 `wasm_gc.*`로 낮추는 일은 그 dialect를
소유한 쪽의 몫이며, 이 절의 규칙은 그렇게 만들어진 `wasm.*` IR에도 똑같이 적용된다.

### Wasm 결과 슬롯

`wasm.func_sig`의 저장 형식과 간접 호출의 명시적 시그니처는
[IR 호출 계약](ir.md#wasmfunc_sig-wasm-호출-계약)을 따른다.

바이너리 코드 생성은 결과 위치의 `core.nil`만 생략하고 나머지 결과의 선언 순서를
보존한다. 생략된 slot은 stack에 값을 남기지 않으며, 생략되지 않은 결과는
[stack 계약](#명시적-지역-변수와-stack-계약)에 따라 소비된다. 다중 결과 호출 후에는
마지막 결과가 stack 맨 위에 있으므로 결과를 역순으로 소비한다. 입력이나 값 위치의
`core.nil`은 생략하지 않고 널을 허용하는 참조로 표현한다.
모든 `wasm.call_indirect`와 `wasm.return_call_indirect`는 exact `wasm.func_sig`를
필수 attribute로 명시한다. Signature가 없으면 lowering과 emission이 실패하며
operand/result 타입이나 상위 함수의 return으로 대체 시그니처를 추론하지 않는다.
두 operation의 callee는 함수 테이블의 `core.i32` 인덱스이며 첫 operand로 둔다.
인덱스는 실행 중에 정해지는 값이고, 테이블 번호는 명령어의 즉치값이므로
`table` attribute로 두며 없으면 테이블 0이다. 함수 타입 인덱스는 operation에
담지 않고 emitter가 signature를 등록한 결과에서 얻는다.
Wasm 코드 생성기는 함수 본문이나 테이블 인덱스에서 호출 규약을 추론하지 않는다.

### 분기와 region 끝의 값

Wasm dialect의 구조적 제어(`wasm.block`, `wasm.loop`, `wasm.if`)에서는 MLIR의
`cf.br`처럼 값을 넘기는 operation이 그 값을 operand로 싣는다. 다른 operation의
위치로 값을 표시하지 않는다.

- 제어가 region 끝에 이르는 region은 `wasm.yield`로 끝난다. Yield는 그 region을
  끝내는 `Terminator`이고, 부모 operation의 결과를 operand로 싣는다. 부모가 결과를
  받지 않으면 operand가 없는 yield이다. `wasm.loop` body의 yield는 loop를 빠져나가
  loop의 결과를 넘긴다.
- `wasm.br`은 대상 label이 받는 값을 operand로 싣는다. `wasm.block`이나 `wasm.if`
  label로 가는 분기는 그 operation의 결과를, `wasm.loop` label로 가는 분기는 loop
  body block argument의 다음 값을 싣는다. Loop로 가는 분기는 block argument마다
  하나씩 순서대로 값을 싣거나, 아무 값도 싣지 않고 argument를 그대로 둔다.
- `wasm.br_if`와 `wasm.br_table`은 값을 싣지 않는다. 이들이 가리키는 label은 분기
  값을 stack에서 받지 않아야 하며, loop label이면 block argument는 그대로이다.
- Label이 [stack에 값을 남기지 않는](#명시적-지역-변수와-stack-계약) 구조적 제어이면,
  즉 결과가 없거나 결과 하나가 `core.nil`이면 yield와 분기가 실은 값은 stack에
  놓이지 않는다. 그 밖의 label에는 실은 값이 결과마다 하나씩 순서대로 stack에
  놓인다.
- `wasm.func` 본문은 `wasm.return`, 꼬리 호출, `wasm.unreachable` 같은 callable
  exit로 끝나며 `wasm.yield`로 끝나지 않는다.

그래서 Wasm 구조적 제어의 모든 block은 [`Terminator`](ir.md#interface와-flag)로
끝나고, 이 operation들은 `NoTerminator`가 아니다.

### Loop 탈출 분기

`scf_to_wasm`은 `scf.loop`를 탈출 label이 되는 `wasm.block` 안의 `wasm.loop`로
낮춘다. Wasm 분기는 대상 label을 그 사이에 있는 `block`, `loop`, `if` label의
수로 가리키므로, loop의 `scf.continue`와 `scf.break`는 그 loop를 낮출 때 함께
낮춘다. 이때 loop 본문 안의 `scf.if`, `scf.index_switch`, `scf.loop`는 이미
Wasm 구조이고, 안쪽 loop의 탈출은 그 loop가 맡는다.
`scf.continue`는 가장 가까운 `wasm.loop`까지의 label 수를, `scf.break`는
그보다 하나 바깥인 탈출 `wasm.block`까지의 label 수를 `wasm.br`의 target으로
쓴다. 따라서 탈출 분기는 loop 본문 바로 아래뿐 아니라 중첩된 if나 switch arm
안에 있어도 된다. `scf.continue`의 operand는 그 `wasm.br`이 loop body block
argument의 다음 값으로 싣고, `scf.break`의 operand는 탈출 block의 결과로 싣는다.
Loop를 감싼 탈출 block은 `wasm.loop`의 결과를 `wasm.yield`로 넘긴다. Loop body는
분기로 끝나므로 이 yield에는 제어가 이르지 않는다.

### Switch 지원 조건

`scf_to_wasm`은 dense switch를 `wasm.br_table` 하나로, 나머지 switch를 case
순서대로 중첩된 비교와 `wasm.if`로 낮춘다. Wasm이 정수를 직접 비교하는 폭은
`i32`와 `i64`뿐이므로
discriminant는 `core.i32`, `core.i64`, `core.index` 중 하나여야 한다.
`core.i64`는 `wasm.i64_eq`로 비교하고, 나머지는 `wasm.i32_eq`로 비교한다.
`core.index`는 Wasm에서 `core.i32`이다. 두 비교 모두 `core.i32` 조건을
만든다. 모든 case 값은 discriminant 타입의 부호 있는 범위에 들어가야 한다. 다른
discriminant 타입과
범위를 벗어난 case 값은 변환을 시작하기 전에 해당 switch와 이유를 담은
conversion 오류로 거부한다. 결과가 있는 switch는 각 `wasm.if`가 그 결과 타입을
선언하고, 안쪽 `wasm.if`의 결과를 바깥 region이 `wasm.yield`로 넘긴다.
결과는 여럿일 수 있으며, `scf.yield`는 같은 순서의 값을 가진 `wasm.yield`가 된다.

### 구조적 제어의 block type

`scf.if`, `scf.index_switch`, `scf.loop`는 결과를 여럿 가질 수 있고, 각 결과는
Wasm 값 하나이다. Lowering은 결과를 묶은 aggregate를 만들지 않는다. `wasm.block`,
`wasm.loop`, `wasm.if`의 Wasm block type은 결과가 없거나 `core.nil` 하나뿐이면 빈
block type, 결과가 하나이면 그 값 타입이고, 둘 이상이면 type section에 등록한 함수
타입 `() -> (결과...)`의 인덱스이다(multi-value의 type-indexed block type).

Wasm에서 `core.nil` 값은 null로 stack에 오르지만, `core.nil` 결과 하나뿐인
구조적 제어는 값을 남기지 않는다. 결과가 여럿인 목록에서는 `core.nil` 결과마다 이
둘 중 하나를 골라야 하므로, Wasm target은 그런 목록을 지원하지 않는다. IR 계약은
`(core.nil, core.i32)` 같은 목록을 허용하지만, `scf_to_wasm`은 변환을 시작하기 전에
`core.nil` 결과가 섞인 다중 결과 `scf.if`, `scf.index_switch`, `scf.loop`를 이유를
담은 conversion 오류로 거부하고 module을 바꾸지 않는다. 그런 목록을 만드는 lowering은
Wasm lowering 전에 `core.nil` 결과를 없애야 한다.

Loop-carried 값은 local로 전달하므로 block type은 매개변수를 갖지 않는다.
이 함수 타입은 같은 입력과 결과를 가진 signature의 타입 인덱스를 함께 쓴다. Yield
없이 끝나는 region은 마지막 operation의 결과 전체를 넘긴다.

### Dense switch의 `br_table` 분기

Discriminant가 Wasm `i32`(`core.i32` 또는 `core.index`)이고 case가 3개 이상이며,
가장 작은 값부터 가장 큰 값까지의 범위가 1024 이하이면서 case 수의 3배 이하인
switch를 dense switch로 본다. 이 기준은 Binaryen이 비교 연쇄를 `br_table`로
바꾸는 기준과 같다. `i64` switch는 `br_table`의 index가 `i32`이므로 항상 비교
연쇄로 낮춘다.

Dense switch는 case마다 하나, default에 하나, 결과를 받는 탈출에 하나씩
`wasm.block`을 중첩한다. 가장 안쪽 block에서 discriminant에서 가장 작은 case
값을 뺀 index로 `wasm.br_table` 하나를 실행한다. 표의 각 칸은 그 값을 가진 첫
case의 label을 가리키고, 어떤 case도 갖지 않는 값은 default label을 가리킨다.
뺄셈은 `i32`에서 wrap되므로 가장 작은 case 값보다 작거나 가장 큰 값보다 큰
discriminant는 부호 없는 index로 표 크기 이상이 되어 `br_table`의 default로
간다. 따라서 별도의 범위 검사를 두지 않는다.

각 case는 자기 label block의 `end` 바로 뒤에 놓이고, case region을 끝내던 yield
대신 그 결과를 operand로 싣는 `wasm.br`로 탈출 block에 분기한다. Default는 탈출
block의 마지막에 놓여 그 block의 결과를 `wasm.yield`로 넘긴다. 결과가 없거나 Wasm
값이 없는 `core.nil` 결과의 switch에서는 분기에 실린 값이 stack에 놓이지 않는다
([분기와 region 끝의 값](#분기와-region-끝의-값)). Yield가 아닌
[`Terminator`](ir.md#interface와-flag)로 끝나는 case는 탈출 block으로 분기하지
않는다. Loop의 `scf.continue`나 `scf.break`는 loop를
낮출 때 case label을 포함한 모든 사이 label을 세어 target을 정하고
([Loop 탈출 분기](#loop-탈출-분기)), `return`, tail call, trap, 그리고 terminal
structured control 뒤의 `wasm.unreachable`은 탈출 block에 이르지 않는다.

### Terminal structured-control 결과

`scf_to_wasm`은 결과가 정확히 하나의 `core.never`이고 사용되지 않으며 뒤에
`func.unreachable`만 오는 `scf.if`, `scf.loop`, `scf.index_switch`를 zero-result Wasm
제어 연산으로 낮춘다. 모든 진입 successor의 region은 단일 블록이고, 마지막 operation이
검증된 `CallableExit` 또는 같은 terminal 판정을 만족하는 중첩 if/loop/switch여야
한다. Native structured-to-CFG lowering과 같은 `RegionBranch`/`CallableExit`
판정을 사용하며, parent 복귀, 불완전한 interface 응답, 오류는 terminal 증거가
아니다. Loop의 continue 순환이나 임의의 다중 블록 CFG는 분석하지 않는다.

Terminal if는 결과 없는 `wasm.if`, terminal loop는 결과 없는 `wasm.block`과
`wasm.loop`가 된다. Resultless switch도 뒤에 `func.unreachable`만 오고 explicit
default를 포함한 모든 arm이 terminal이면 결과 없는 Wasm 분기 구조를 만든다. Source
switch에 결과를 추가하지 않으며 일반 fallthrough switch의 계약은 유지한다.
Wasm 검증기는 각 structured block의 `end` 뒤에 branch 내부의 도달 불가능성을
전파하지 않는다. Shared IR은 모든 block이 terminator로 끝나야 하므로 terminal
제어 연산 뒤에 이미 `func.unreachable`을 두며, 이것이 `wasm.unreachable`로 낮아져
그 자리를 채운다. `scf_to_wasm`이 따로 `wasm.unreachable`을 넣지 않는다.

중첩 pattern이 source operation을 바꾸기 전에 공통 `StructuredControlAnalysis`를
조회한다. Wasm 소비자는 switch 지원 조건과 `Never` 결과의 적법성을 검사하고,
`Never` 결과 제거와 terminal switch의 결과 없는 분기 생성을 별도 변환 결정으로
기록한다. 분석 자체는 Wasm 지원 조건을 검사하거나 conversion 오류를 만들지
않는다. Pipeline 진입점의 사전 검사와 SCF lowering 사이에 다른 pass가 실행되면
분석을 다시 계산하고, 변환 직전에는 캐시를 무효화한 뒤 결정만 pattern에 전달한다.
사용 중이거나 terminal 증명이 안 되는 `Never` 결과는 mutation 전에 거부한다.
결과 제거 API는 모든 기존 결과가 미사용이고 새 결과가 비어
있음을 확인하며, 일반 rewrite의 결과 개수 일치 조건을 완화하지 않는다.

이 규칙은 일반 `never`/`nil` 치환이 아니며 기존 `core.nil`과 다른 값 결과는
보존한다. `Never` 값의 지역 변수나 block argument를 만들거나 emitter에
`core.never` 표현을 추가하지 않는다.

### 생성 operation의 타입 출처

Wasm 경계를 넘어 새로 생성되는 모든 `wasm.*` operation의 result type과 block
argument type은 lowering을 실행하는 쪽이 준 Wasm target `TypeConverter`가 만든
값이어야 한다. 입력 IR의 타입 spelling을 그대로 복사하면 Wasm 타입이 아닌 타입이
backend-ready 경계까지 남아, physical assignability와 GC layout 검증이 정상
producer를 거부한다.

Pass가 새 operation을 만들며 결과 타입을 정할 때는 identity converter 대신
Wasm target converter를 사용하고 `PatternRewriter::result_type` /
`result_types`로 result type을 읽는다. `scf.loop` body처럼 새 operation이
detached region을 소유하면 그 region의 block argument도 같은 converter가 만든
타입으로 선언한다. Operand type은 producer가 정한 값
타입이므로 여기서 다시 변환하지 않는다. 이미 존재하는 `wasm.*` operation의
결과를 검증할 때는 candidate의 변환된 result 목록과 비교하며, 변환된
signature를 still-unconverted operation과 맞대지 않는다.

### Nil 값과 callable result의 구분

`core.nil`을 값으로 생성하는 Wasm 연산은 `ref.null none`을 포함한 실제 stack 값을
만들며, 그 값은 다른 결과처럼 [stack 계약](#명시적-지역-변수와-stack-계약)에
따라 소비된다. 사용되지 않은 nil 값도 stack에 남겨 두지 않는다. 반면 callable의
`core.nil` result slot은 생략하므로 stack에 값을 남기지 않는다. 이 구분은 nil을
인자나 필드로 전달하는 것과 zero-result call을 모두 보존한다.

### Trap

`func_to_wasm`은 `func.trap`과 `func.unreachable`을 모두 `wasm.unreachable`로
낮춘다. Wasm의 `unreachable` 명령은 operand가 없으므로
`func.trap`의 `code`는 Wasm module에 남지 않는다. Module은 원인을 알리는 host
import를 부르지 않으며, host는 trap이 일어났다는 사실만 본다. 값을 내는
`wasm.if`의 arm이 `wasm.unreachable`로 끝나면 그 arm은 결과를 남기지 않는다.
`unreachable` 뒤의 stack은 어떤 결과 타입과도 맞는다.

### 올바른 꼬리 호출 계약

[WebAssembly 3.0 validation](https://webassembly.github.io/spec/core/valid/instructions.html#valid-return-call-indirect)은
`return_call`, `return_call_indirect`, `return_call_ref`의 tail-call 형식과 caller
result matching을 정의한다. `func_to_wasm`은 다음 경로를 구현한다:

| Shared IR | Wasm IR | Encoder |
| ---- | ---- | ---- |
| `func.tail_call` | `wasm.return_call` | `wasm_encoder::Instruction::ReturnCall` |
| `func.tail_call_indirect` | `wasm.return_call_indirect` | `wasm_encoder::Instruction::ReturnCallIndirect { type_index, table_index }` |

`func.tail_call_indirect` lowering은 callee table index와 argument를 기존
`call_indirect`와 같은 순서로 평가하고, callee `func.func_sig`에서 `type_index`를
결정한다. Tail transfer의 검증은 callee signature의 결과 목록이 둘러싼 함수의
결과 목록과 호환되는지만 본다. 의미적 호출 규약이나 symbol visibility로
판정하지 않는다. Wasm에는 별도의 기계 호출 규약이 없고, Wasm signature는 공통
signature의 입력과 결과 타입만으로 만든다.
`wasm.return_call_indirect`는 result local을 만들지 않는다. 일반 source-data
indirect call만 `wasm.call_indirect`를 유지한다.

### 모듈 수준 자원의 선언

Operation을 낮추는 단계는 그 결과가 의존하는 모듈 수준 자원을 같은 단계에서 IR에
선언한다. 자원은 passive data segment, host import, linear memory이며, 같은 자원이 이미
선언되어 있으면 재사용한다. 뒤의 단계와 모듈 조립은 IR에 선언된 자원만 읽는다. 앞
단계의 입력에서 정한 배치 결정을 IR 밖으로 넘겨받지 않는다. Data index는 모듈 안
`wasm.data` operation의 순서이다. 모듈 조립은 선언된 memory를 export하고 entrypoint
export를 추가할 뿐, 자원을 새로 계획하지 않는다.

---

## Emission 경계

### Bodyless 선언의 처분

Backend-ready 경계에는 본문 없는 `wasm.func` 선언이 남을 수 있다. 호출이 다른
operation으로 바뀐 뒤에도 남은 외부 함수 선언이 그렇다. Wasm module은 import가 아닌
모든 function에 code entry와 body를 요구하므로 bodyless 선언은 explicit import로만
emit될 수 있다.

본문 없는 선언이라는 사실만으로 import나 adapter를 합성하지 않는다. 남은 참조에는
선언의 signature와 호환되는 명시적 import 또는 본문을 요구한다. 바인딩 없는 선언은
미참조일 때만 emission에서 제외하며, 참조가 남으면 오류다.

선언·정의·malformed 분류는 [공통 본문 구조](ir.md#callable-본문-구조)를 따른다.
Emitter는 malformed를 먼저 거부한 뒤 IR을 수정하지 않는 read-only 처분을 수행한다.

- 함수 심볼 참조는 마지막 helper rewrite 이후의 최종 IR에서 새로 수집한다. 이전
  단계의 resolved-reference 사실이나 cached 분석을 재사용하지 않으므로, 오래된
  사실이 살아있는 참조를 가리거나 무참조 선언을 잘못 남기지 않는다.
- 참조 모델은 최종 경계에 허용된 연산만 다룬다. `wasm.call`과
  `wasm.return_call`의 `callee`, `wasm.ref_func`의 `func_name`,
  `wasm.export_func`의 `func`가 함수 심볼을 지칭한다. `wasm.elem`은 자식 `funcs`
  region을 재귀 순회해 그 안의 `wasm.ref_func`를 element segment 참조로 분류한다.
  Container 연산이 스스로 심볼 속성을 갖지 않는다는 사실은 자식 참조 사용을
  부정하지 않는다.
- 모델에 없는 연산이 함수 심볼 속성을 소유하거나, 모델에 있는 연산의 심볼 속성이
  없거나 malformed면 silent non-user로 넘기지 않고 거부한다.
- 참조가 없는 well-formed bodyless 선언만 emitted definition/type-index/code 목록에서
  제외한다. 본문 없는 선언을 남기는 것 자체는 오류가 아니다.
- 살아남은 참조의 목적지는 import-first 인덱싱을 유지한 명시적 `wasm.import_func`의
  `sym_name` 또는 본문 보유 `wasm.func`여야 한다. 그렇지 않으면 bodyless 선언과
  미해결 참조를 각각 정확한 진단으로 구분해 보고한다.
- 본문이 있는 함수와 명시적 import는 그대로 emit된다. `wasm.func`의 다른 속성은
  `wasm.import_func` 바인딩을 대신하지 않으며, 본문 구조 판정에도 참여하지 않는다.

이 처분은 공통 DCE reachability나 인증된 intrinsic 삭제와 별개다. IR을 변경하지
않고 emission 목록만 좁히며, 대상 심볼 삭제를 다른 pass에 위임하지 않는다. 본문의
local 배정은 처분이 아니라 그 앞의
[`ExplicitLocals`](#명시적-지역-변수와-stack-계약) pass가 맡는다.

### 명시적 지역 변수와 stack 계약

Wasm local은 IR이 소유한다. Emission 경계는 `validate_wasm_ir` 뒤에 본문이 있는
각 `wasm.func`에 `ExplicitLocals` pass를 실행한다. 이 pass는
[stack에 남는 값](#stack에-남는-값)을 뺀 SSA 값에 local을 배정하고, local을 거치는
경로를 `wasm.local_get`과 `wasm.local_set` operation으로 IR에 드러낸다. 다만 사용자
바로 앞에서 읽는 함수 parameter는 아래 계약대로 operand로 그대로 둔다.
Parameter는 local `0..n`이고, 나머지 local의 IR 타입은 순서대로 `wasm.func`의
`locals` attribute에 둔다. Local의 타입은 그 local에 담기는 값의 IR 타입과 같다.
Emitter는 local을 배정하지 않고 `locals`를 Wasm 값 타입으로 바꿔 선언할 뿐이다.

Pass를 거친 IR은 다음 stack 계약을 만족한다.

- 각 operation은 stack operand를 stack 맨 위에서 순서대로 소비한다. 이 순서는
  `wasm` dialect의 `StackOperandOrder` interface가 정하며, 기본값은 operand
  순서이다.
- 함수 parameter, 즉 `wasm.func` 입구 block의 argument는 stack operand의 마지막
  연속 구간에 그대로 쓸 수 있다. Emitter는 그 operation 바로 앞에서 이 operand를
  차례로 parameter의 local에서 읽는다. 그보다 앞에서 읽어야 하는 parameter는
  `wasm.local_get`으로 쓴다.
- Operation이 stack에 남기는 결과는 같은 block의 뒤쪽 operation이 정확히 한 번
  소비한다. Stack에 값을 남기지 않는 결과에는 사용이 없다. 그 밖의 block argument에도
  사용이 없으며, 그 값은 block argument의 local에서 읽는다.
- `wasm.yield`와 `wasm.br`은 stack에 놓이는 값만 operand로 남기며, 그 값들을 다른
  operation처럼 stack 맨 위에서 operand 순서대로 소비해 region의 결과나 label의
  값으로 넘긴다. Stack에 놓이지 않는 값은 operand에서 뺀다.
- Loop-carried 값은 loop body block argument의 local에 `wasm.local_set`으로
  쓴다. 그래서 `wasm.loop`에는 init operand가 없고, loop로 가는 분기에도 operand가
  없다. 분기가 실었던 값은 모두 stack에 놓인 뒤 마지막 argument부터 차례로 local에
  쓰이므로, 한 argument의 새 값이 다른 argument의 이전 값을 읽어도 된다.
- 무조건 분기, return, tail call, `wasm.unreachable` 뒤에서는 block 끝에 값이
  남아도 된다. 그 밖의 block 끝에서 stack은 비어 있다.

Stack에 값을 남기는지는 backend 표현 규칙이 정한다. Call과 indirect call의
`core.nil` 결과 slot, 결과가 `core.nil`인 structured control, 그리고 어떤
`wasm.yield`나 `wasm.br`도 label로 값을 넘기지 않는 `wasm.if`의 결과는 stack에
값을 남기지 않는다. 한 arm이 yield나 분기로 값을 넘기면 다른 arm은 trap이나
return으로 끝나도 되며, 그 `wasm.if`는 결과를 가진다. `wasm.nop`은 결과
타입이 `wasm.func_sig`, `wasm.funcref`, `wasm.anyref`, `wasm.structref`,
`core.nil`일 때만 그 `ref.null`을 남기고, 다른 타입이면 값을 남기지 않는다. 이런
결과를 읽는 곳은 대입되지 않은 그 결과의 local, 즉 local의 기본값을 읽는다.

Emission 경계는 emitter 직전에 이 계약을 한 곳에서 검사하고, 어긋나면 그
operation을 진단과 함께 거부한다. Emitter는 각 operation의 명령어와 그 바로 앞의
parameter 읽기만 직렬화하며, 그 밖의 값의 위치를 추론하지 않는다.

### Stack에 남는 값

`ExplicitLocals`는 local을 배정하기 전에 `Stackify` 분석을 읽는다. 이 분석은
LLVM WebAssembly backend의 RegStackify처럼 어떤 값이 local을 거치지 않고 stack에
남을지 정하며, IR을 바꾸지 않는다. Operation을 옮기지 않으므로 side effect의 순서는
그대로이다.

- Operation이 stack에 남기는 결과 하나가 사용이 정확히 하나이고, 그 사용자가 같은
  block의 뒤쪽 operation이며, 그 사용자가 operand를 꺼낼 때 그 값이 stack에서 제자리에
  있으면 그 값은 stack에 남는다. 이런 값에는 local이 없고 `wasm.local_set`도
  `wasm.local_get`도 없다.
- 사용자의 stack operand는 앞부분이 stack에 남은 값과 local에서 읽는 값이고, 뒷부분이
  사용자 바로 앞에서 local에서 읽는 값이다. 앞부분은 stack 위쪽부터 차례로 맞춘다.
  Stack에 남은 값은 stack 맨 위에 순서대로 있어야 하고, 그 사이에 오는 local operand는
  바로 위 값의 계산이 시작되기 직전으로 `wasm.local_get`을 앞당긴다. 이렇게 맞출 수
  없으면 그 사용자가 쓰는 값은 모두 local에 둔다.
- `wasm.local_get`을 앞당겨도 읽는 값은 같다. Local은 그 값의 정의에서 한 번만
  대입되고, loop body block argument의 local은 loop로 가는 분기에서만 다시 대입되며,
  그 분기 뒤로는 사용자에게 이르지 않는다. 그래서 앞당긴 local은 같은 block에서 그 앞에
  정의된 값, block argument, 또는 바깥 region에서 정의된 값의 local뿐이다.
- `wasm.yield`와 `wasm.br`은 stack에 놓이는 값을 넘길 때 그 값들의 사용자이다.
  Loop로 가는 분기는 실은 값 모두의 사용자이며, 그 값들을 stack에 올린 뒤 역순으로
  대응하는 block argument의 local에 쓴다. 쓰기 전에 모든 값을 읽으므로 이 대입은
  병렬 대입이며, `scf.continue %b, %a`처럼 argument끼리 값을 바꾸는 backedge도 옛
  값을 잃지 않는다.
- Stack에 값을 남기지만 사용이 없는 결과는 local에 쓰지 않고 `wasm.drop`으로 버린다.
- `wasm.loop`의 init 값은 stack에 남기지 않고 local에서 읽는다.

---

## WasmGC 타입 처리

### Backend에서 타입 수집

`trunk-ir-wasm-backend`는 builtin GC type layout을 먼저 예약하고, `wasm.*`
연산들에서 user type 정보를 수집한다:

```rust
// wasm.struct_new 연산에서 타입 정보 추출
// @Point 타입과 필드 타입들을 수집
%p = wasm.struct_new @Point (%x: f64, %y: f64) : ref<@Point>

// wasm.array_new에서 배열 타입 정보 추출
%arr = wasm.array_new @IntArray (%len) : ref<@IntArray>
```

### Type Section 생성

수집된 타입 정보로 WasmGC type section을 생성한다. Builtin layout은 다음과 같고
user-defined type은 그 뒤에 배치된다:

| Index | Type |
| ---: | --- |
| 0 | `BoxedF64` |
| 1 | `Closure { entries: i32 }`, function table index를 첫 필드로 가진 struct의 base |
| 2 | `Described { descriptor: i32 }`, 정수 descriptor를 첫 필드로 가진 struct의 base |
| 3+ | user-defined structs and arrays |

이 표는 backend-ready builtin layout의 규범적 최종 계약이다. Emitter와 layout
verifier는 closure 1, described 2, user-defined type 3+를 정확히
사용하며 그 밖의 index를 예약하지 않는다.
Index 0은 `"boxed_f64"`, index 1과 2는 `"closure"`, `"described"`
[runtime layout 식별자](ir.md#runtime-layout-식별자)로만 정해진다.

[`core.index`](ir.md#coreindex-주소-폭-정수)는 module memory의 index type이 된다.
32비트 memory에서는 `core.i32`, memory64에서는 `core.i64`다. `arith` lowering은
`core.index` 연산을 그 폭의 연산으로 바꾼다.

Struct 이름이나 원소 타입이 같더라도 식별자가 없는 타입은 builtin layout이 아니다.

```wasm
;; 생성된 type section 예시
(rec
  (type $Node (struct (field i32) (field (ref null $Node)))))
(type $Point (struct (field f64) (field f64)))
```

#### GC 배열 index

WasmGC 배열 명령(`array.new`, `array.new_fixed`, `array.get`, `array.set`,
`array.len`, `array.copy`)의 index와 길이는 memory의 index type과 관계없이 `i32`다.
`wasm_gc` 배열 operation을 만드는 lowering은 `core.index` 값을 이 폭에 맞춘다.

- 32비트 memory에서는 `core.index`가 이미 `i32`이므로 그대로 넘긴다.
- memory64에서 index와 길이는 `i32`의 부호 없는 범위를 넘으면 trap한 뒤 `i32`로
  좁힌다. GC 배열의 길이는 이 범위 안에 있으므로 좁힐 수 없는 index는 어차피 범위
  밖이다.
- `array.len`의 결과는 0 확장으로 `core.index`가 된다.

### Structural GC 타입

`wasm_gc`의 struct와 배열 타입은 structural이다. 이름이 아니라 필드 표현으로
식별하므로, 필드 표현이 같은 두 struct는 같은 GC 타입을 쓴다. 이름으로 구별해야 하는
값은 그 구별을 필드에 담는다.

- Struct의 타입은 `wasm_gc.struct<T...>`이다. 매개변수는 각 필드의 Wasm 저장
  표현이며, 같은 매개변수 목록은 interning으로 같은 타입이 된다.
- 배열 연산의 GC 타입은 `wasm_gc.array<E>`다. 원소 타입이 같은 배열은 같은 GC
  타입이다. Builtin 배열 layout은 없다.
  - 원소가 scalar인 배열은 자기 `wasm_gc.array<E>`를 그대로 쓰고, 배열 연산은
    cast 없이 쓴다. 원소가 다른 타입을 가리키지 않으므로 재귀 GC 타입이 생기지
    않는다.
  - 원소가 참조인 배열은 값, 필드, signature에서 erased `wasm.arrayref`로 두고,
    배열 연산은 operand를 자기 GC 배열 타입으로 cast한 뒤 쓴다. 원소가 그 배열을 담은
    struct를 다시 가리키면 재귀 GC 타입이 되기 때문이다.

  Wasm backend는 unmanaged `core.array`를 GC 배열로 다루지 않는다.
- Backend는 builtin layout을 [`layout`](ir.md#runtime-layout-식별자) 식별자로만
  식별하고, 그 타입의 dialect나 이름을 보지 않는다. Backend에 도달하는 타입 가운데
  `wasm`, `wasm_gc`, `core`의 타입이 아닌 것은 `layout`을 가진 builtin layout뿐이다.
- GC 인덱스 할당은 모듈이 언급하는 모든 `wasm_gc.struct`(연산의 타입 속성, 값과
  signature의 타입, 다른 struct의 필드)에 concrete index를 준다. 사용자 index를 받은
  타입 목록은 index 순서대로 module의 `wasm_gc.types` 속성에 남고, emission은
  structural struct의 필드를 접근 연산에서 추론하지 않고 그 타입의 매개변수에서
  읽는다.
- Null을 허용하는 참조는 `(ref null $t)`여야 한다. Non-null 참조를 null을 허용하지
  않는 참조로 낼지는 emission이 정한다.
- Erased 참조에서 concrete struct로 돌아가는 `ref.cast`는 필드 표현만 확인한다. 같은
  GC 타입을 쓰는 다른 종류의 값도 통과한다.
- Builtin layout은 예약 index를 쓴다.

### Wasm GC subtype

WasmGC subtype 관계는 `wasm_gc.struct`의 type 속성 `supertype`으로만 선언한다.

- 값은 GC struct 타입이다. 다른 `wasm_gc.struct`이거나 예약 index를 받는 builtin
  struct layout(`Described`, closure base 등)이다.
- Supertype의 필드는 subtype 필드의 앞부분과 같다. 같은 위치의 필드는 물리 타입과
  mutability가 같으며, 앞부분 필드의 mutability는 supertype의 것을 따른다.
- 일반 type 속성처럼 interning identity에 참여한다. 필드가 같아도 supertype이 다르면
  다른 GC 타입이다.
- Emission은 이 속성으로 `sub` 선언의 supertype index를 정한다. 다른 타입의
  supertype인 타입은 final이 아니고, 나머지 타입은 final이다. 필드 모양이 prefix처럼
  보인다는 사실에서 subtype 관계를 추론하지 않는다.
- Subtype 참조는 변환 없이 supertype 자리에 놓이고, 반대 방향은 `ref.cast`가
  필요하다.

### GC 인덱스 등록의 소유권

GC 연산의 concrete `type_idx`는 해당 연산이 접근하는 레이아웃을 지정한다.
수집기는 이를 근거로 입력·결과의 추상 Wasm 참조 타입을 concrete 타입으로
전역 등록하지 않는다. `structref`·`anyref` 인자와 필드는 다른 함수의
projection, 생성 또는 참조 연산의 등장 순서와 무관하게 추상 타입을 유지한다.
Concrete nominal 타입의 등록과 연산별 narrowing cast는 그대로 유지한다.

### GC struct 필드의 scalar 표현

필드를 선언하는 structural 타입이 없는 GC struct는 접근 연산에서 필드를 수집한다.
이 수집은 타입 비교와 저장 전에 Wasm의 물리적 scalar 표현을 정규화한다.
`core.i1`과 `core.i32`는 모두 Wasm `i32` 필드로 표현하므로,
생성·읽기·쓰기에서 두 타입이 섞이더라도 수집 순서와 무관하게 `i32`를 사용한다.
이 동등성은 `core.i1`의 target 표현에 한정한다. `i64`, 부동소수점, 참조 타입의
불일치를 같은 크기나 비슷한 레이아웃으로 허용하지 않는다.

### 좁은 정수 표현

Wasm에는 `i8`과 `i16` 값 타입이 없다. `core.i8`과 `core.i16` 값은 `i32`에 담고
상위 비트는 정하지 않는다. 값을 읽는 쪽이 필요한 만큼 정규화한다.

- 상위 비트가 결과의 하위 비트에 영향을 주지 않는 연산(`addi`, `subi`, `muli`,
  `andi`/`ori`/`xori`, `shli`, 상수)은 정규화 없이 `i32` 명령으로 낮출 수 있다.
- `extui`는 폭만큼의 mask(`i32.and`)로, `extsi`는 `i32.extend8_s`/`i32.extend16_s`로
  정규화한다. 결과가 `i64`면 그 뒤에 `i64.extend_i32_u`/`i64.extend_i32_s`를 둔다.
  `trunci`는 `i64` 입력이면 `i32.wrap_i64`로, `i32` 입력이면 결과 폭의 mask로
  낮춘다.
- 상위 비트가 결과에 영향을 주는 연산(`cmpi`, `divsi`/`divui`, `remsi`/`remui`,
  `shrsi`/`shrui`, `sitofp`/`uitofp`)은 좁은 정수에서 낮추지 않는다. 이 연산은
  target 변환 경계에서 거부된다.
- Packed 배열(`wasm_gc.array<core.i8>`, `wasm_gc.array<core.i16>`)의 원소 읽기는
  `array.get_u`로 낮춘다. 상위 비트를 정하지 않으므로 `array.get_s`도 맞지만 하나로
  고정한다. 쓰기는 `array.set`이 하위 비트만 저장한다.

`core.i1`은 이 규칙의 대상이 아니다. `core.i1`은 `i32`의 0 또는 1로 정규화된 값이다.
결과가 최하위 비트 위를 바꿀 수 있는 연산(`subi`, `muli`, `negi`, `shli`)은 결과에
`i32.and 1`을 적용하고, `core.i1` 상수는 0 또는 1로 낮춘다. `wasm.i32.add`는
`core.i32` operand만 받으므로 `core.i1`의 `addi`는 낮추지 않는다. `core.i1`의
부호 있는 순서 비교는 방향을 뒤집은 부호 없는 비교(`slt`는 `i32.gt_u`)로 낮춘다.
`core.i1`의 `divsi`, `remsi`, `shrsi`는 [Cranelift 백엔드](cranelift-backend.md#cranelift-정수보다-좁은-정수)와
같은 부호 없는 연산으로 바꿔 써서 `i32.div_u`, `i32.rem_u`, `i32.and`/`i32.xor`로
낮추고, `shrsi`는 명령 없이 `value`를 낸다. `divsi`의 overflow는 0으로 나누기
trap이 된다.
그 밖에 부호 있는 해석이 필요한 연산은 [Cranelift 백엔드](cranelift-backend.md#cranelift-정수보다-좁은-정수)와
같이 부호 확장한 값으로 계산하거나, 낮추지 않고 변환 경계에서 거부한다.

### 물리적 참조 할당 가능성

WasmGC의 서브타이핑은 non-coercive이고 concrete struct 타입은 `struct`의
서브타입이므로, concrete struct 참조는 추상 참조 슬롯에 런타임 캐스트 없이
대입된다. 인자, 결과, 정확 indirect/tail 시그니처 경계는 모두 하나의 물리적
할당 가능성 관계를 공유하며, 그 관계는 다음 확장만 인정한다.

| 값 타입 | 슬롯 | 판정 |
| --- | --- | --- |
| builtin 레이아웃 인덱스를 갖는 타입 | 같은 인덱스를 갖는 다른 표기 | 허용 |
| builtin 레이아웃 인덱스를 갖는 struct | `structref`, `anyref` | 허용 |
| `supertype`을 가진 `wasm_gc.struct` | 그 supertype과 그 위의 supertype | 허용 |
| supertype | 그 subtype | 거부 (downcast) |
| `wasm_gc.struct` | `structref`, `anyref` | 허용 |
| `wasm_gc.array` | `arrayref`, `anyref` | 허용 |
| 등록 근거가 없는 타입 표기 | `structref`, `anyref` | 거부 |
| `anyref` | `structref` | 거부 (downcast) |
| `arrayref`, `funcref`, `externref`, `i31ref` | `structref` | 거부 |
| `structref` 또는 등록된 struct | `arrayref` | 거부 |

여기서 "등록"은 backend-ready 경계에서 해당 타입이 concrete GC 인덱스를
받는지를 뜻한다. 근거가 되는 것은 builtin 레이아웃 인덱스와 `wasm_gc.struct`뿐이며, 타입 이름이나 레이아웃 모양만으로는 등록을
추론하지 않는다. 추상 참조에서 concrete 타입으로
좁히는 방향은 `wasm.ref_cast`가 필요하므로 검증에서 거부한다.

---

## 설계 결정 배경

### Target-independent dialect에 GC 타입을 두지 않는 이유

Cranelift 팀의 교훈 참고 ([Stack Maps 문서](https://bytecodealliance.org/articles/new-stack-maps-for-wasmtime)):

> IR 코어에 GC 참조 타입을 넣으면 복잡해진다. Frontend가 처리하는 게 낫다.

Cranelift는 초기에 GC 참조를 IR 전체에서 추적했으나, 다음 문제 발생:

- 전용 참조 타입이 최적화 방해
- Mid-end에서 safepoint spill/reload가 보이지 않아 버그 발생
- 복잡성 증가

해결책: "User Stack Maps" - frontend가 GC 관련 처리를 담당

**TrunkIR에서의 적용:**

- Target-independent dialect(`core`, `func`, `arith`, `scf`, `cf`, `mem`)에 GC
  참조 타입이나 GC 연산을 두지 않는다.
- WasmGC-specific 개념 (type indices, builtin type layout, ref/nullability)은
  `wasm`, `wasm_gc` dialect와 backend가 다룬다.

### wasm dialect의 역할

`wasm` dialect는 Wasm 명령어에 대응하는 operation을 가진다.

- `wasm.struct_new`, `wasm.struct_get`, `wasm.struct_set`
- `wasm.array_new`, `wasm.array_get`, `wasm.array_set`
- 기타 Wasm 명령어들

Type section은 backend가 이 operation들이 가리키는 타입을 모아 만든다.

### 크레이트 역할 분담

- `func`, `arith`, `scf`의 lowering과 emission → `trunk-ir-wasm-backend`
- 다른 dialect의 lowering과 pipeline 조율 → 그 dialect를 소유한 compiler

Emission 경계는 `wasm.*` operation과 그 경계가 허용한 선언만 받고, 다른 dialect의
operation이 남은 module을 거부한다.

---

## References

- [Wasm 3.0 Release](https://webassembly.org/news/2025-09-17-wasm-3.0/)
- [WebAssembly 3.0 tail-call validation](https://webassembly.github.io/spec/core/valid/instructions.html#valid-return-call-indirect)
- [WasmGC Proposal](https://github.com/WebAssembly/gc/blob/main/proposals/gc/Overview.md)
- [Cranelift Stack Maps](https://bytecodealliance.org/articles/new-stack-maps-for-wasmtime)
- [MLIR Dialects](https://mlir.llvm.org/docs/Dialects/)
