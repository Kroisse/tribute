# Runtime Type Descriptors

Tribute 값의 저장 모양과 runtime 타입 정보를 나눈다. 저장 모양(layout)은
target lowering이 다루는 structural한 사실이고, 이름·필드 이름·필드 종류 같은
nominal 정보는 runtime 타입 descriptor가 소유한다. 값은 자기 descriptor를
가리키며, 메모리 해제·값 출력·variant 판별이 이 descriptor를 읽는다.

Wasm target의 linear memory 표현은 native와 같은 RC object와 RTTI table을 쓰므로
이 문서의 native 규칙([Native 배치](#native-배치)를 포함해)을 그대로 따른다
([wasm-backend.md](wasm-backend.md#linear-memory-표현)). 이 문서가 "Wasm"으로 따로
적은 규칙은 Wasm target의 전환용 WasmGC 표현의 것이다.

## 개요

| 개념 | 소유하는 사실 | 성격 |
| ---- | ---- | ---- |
| layout | field offset, 크기, 필드의 물리 표현 | structural. 모양이 같으면 같은 layout |
| descriptor | 이름, 필드 이름, 필드 종류, 해제 방법, variant 소속 | nominal. 소스 타입의 인스턴스마다 하나 |

**설계 원칙:**

- 이름은 IR 타입에서 지워져도 runtime에서 지워지지 않는다. Nominal layout을
  해석하는 단계가 끝나면 IR의 struct 타입은 이름 없는
  [structural struct](tribute-dialects.md#nominal-수준과-structural-수준)가 되고,
  그 아래에서 이름이 필요한 일은 모두 descriptor를 거친다.
- 저수준 layout 타입이 갖는 identity는 runtime 동작이 달라지는 경우로 한정한다.
  Layout이 같고 runtime 동작이 같은 두 소스 타입은 layout을 공유하며 descriptor로만
  구별된다.
- Descriptor는 runtime이 값만 보고 그 모양을 알아낼 수 있게 한다. 제네릭으로
  지워진 `anyref` 값도 가리키는 대상의 descriptor로 모양을 안다.

이 문서는 값 출력 기능(예: 값을 그대로 보여 주는 `echo`/`inspect`류 기능)이 기대는
runtime 정보를 정한다. 그런 기능의 문법과 출력 형식은 이 문서의 범위가 아니다.

## 표현은 의미에 드러나지 않는다

소스 언어에는 값의 identity를 관찰하는 수단이 없다.

- 데이터는 불변이다. 한쪽에서 바꾼 것이 다른 쪽에 보이는 일이 없다.
- 동등 비교는 타입마다 정의한 함수이며 내용을 비교한다. Scalar는 값을, `String`과
  `Bytes`는 바이트를 비교한다. 두 값이 같은 object인지 묻는 연산은 없다.
- 주소를 드러내는 연산이 없다.
- 바깥 세계와 주고받는 값은 [경계에서 복사](host-interface.md#경계를-넘는-값)하므로,
  host도 Tribute object의 identity를 보지 못한다.

그래서 값이 heap object인지, 다른 값 안에 inline으로 놓였는지, 여러 곳이 한 object를
공유하는지는 프로그램의 결과를 바꾸지 않는다. 각 타입의 표현은 compiler가 target과
인스턴스마다 고르는 구현 사항이다. 표현에는 boxing 여부, field 배치, 공유가 포함된다.
소스에는 표현을 지정하는 문법이 없고, 코드 작성자는 표현을 고려하지 않는다.

- Monomorphization이 각 인스턴스의 layout을 정하므로 compiler는 인스턴스마다
  표현을 고를 수 있다. 값이 `anyref`로 지워지는 자리에서는 compiler가 그 값을
  descriptor를 가진 object로 감싼다. 그래서 지워진 값도 위 설계 원칙대로 자기
  모양을 알린다.
- 표현은 representation/ABI 경계의 [표현 선택](abi-boundary.md#표현-선택)이 타입마다
  정한다. 값은 object에 담기거나(boxed), SSA 값으로 쪼개지고 다른 object 안에
  inline으로 놓인다(unboxed). 어느 쪽이든 한 타입의 layout은 하나다.
- 제네릭 코드를 인스턴스 사이에 공유하는 compilation 전략도 이 원칙 안에 머문다.
  그런 전략이 균일한 boxing을 요구하더라도 compiler 내부의 선택으로 남으며, 소스에
  드러나는 규칙이 되지 않는다.

Identity를 관찰하게 만드는 기능은 이 원칙을 깬다. 포인터 동등 비교, 가변 참조,
주소 기반 hash, weak 참조가 그 예다. 이런 기능은 표현 선택에 어떤 제약을 거는지
함께 정해서 들인다. 가변 참조가 [비순환 object 그래프](rc.md#비순환-object-그래프)
계약에 대해 그러듯이.

---

## Descriptor 단위

Descriptor는 runtime에 할당되는 값의 종류마다 하나다. Unboxed로 고른 struct도
descriptor를 가진다. 그 값이 다른 object 안에 inline으로 놓일 때 바깥 descriptor가 이
descriptor를 가리키며, 강제 위치에서 object에 담길 때도 같은 descriptor를 쓴다.

- 소스 struct의 인스턴스마다 하나. 특수화된 제네릭 struct는 특수화 인자마다
  별개의 descriptor를 가진다. 타입 자신의 row 인자는
  [인스턴스를 가르지 않으므로](generics.md#nominal-타입-수집과-재작성)
  `Callback({}, Int)`와 `Callback({State(Int)}, Int)`처럼 row 인자만 다른 두 타입은
  layout과 descriptor를 공유한다. Row는 값의 runtime 표현을 바꾸지 않는다.
- 소스 enum의 각 variant마다 하나. 같은 enum의 variant descriptor는 같은 enum
  descriptor를 가리킨다.
- Compiler가 할당하는 값마다 하나. Boxing된 `Bool`, `Nat`, `Int`, `Float`,
  compiler 소유 layout(closure 등)이 여기에 속한다. RC 객체로 할당하지 않는
  unmanaged 값은 descriptor를 갖지 않는다. `Bytes`의 값은 표현 struct
  `Bytes::Repr`의 값이므로 다른 소스 struct처럼 descriptor를 받는다.
- Native closure는
  [closure 저장 layout](tribute-dialects.md#closure-저장-layout)마다 하나다.
  Capture 타입 목록이 같은 closure는 layout과 descriptor를 공유하고, capture 없는
  closure는 base layout의 descriptor를 쓴다. Convention table 필드의 종류는 unmanaged
  포인터이고, capture 필드의 종류는 다른 할당 필드처럼 의미 타입에서 정한다. 필드
  이름은 없다.
  Wasm closure의 descriptor는 [Wasm 배치](#wasm-배치)가 정한다.
- Native 배열은 `adt.array` 타입마다, 곧 원소 타입마다 하나다. 필드 목록 대신
  원소의 필드 종류 하나를 가지며, 원소 수는 값마다 다르므로 값이 스스로 가진다.
  원소가 `core.i8`인 byte 배열은 runtime도 할당하므로 그 descriptor는 예약
  번호를 쓴다([RTTI table](rc.md#rtti-table)).
  Wasm 배열의 descriptor는
  [Wasm 배치](#wasm-배치)가 정한다.

이름만 다르고 모양이 같은 두 struct는 같은 layout을 쓰고 서로 다른 descriptor를
가진다. 같은 소스 타입을 서로 다른 layout으로 표현하는 일은 없다.

## Descriptor 내용

| 항목 | 뜻 |
| ---- | ---- |
| kind | struct, variant, enum, compiler 소유 값, 배열 |
| 이름 | 정규화된 nominal 이름. 특수화 인자를 포함한다 |
| 소속 | variant이면 소속 enum descriptor와 variant tag |
| 필드 | 선언 순서의 필드 목록. 필드마다 이름과 필드 종류 |
| 해제 정보 | 값이 해제될 때 함께 release할 필드. 필드 종류에서 유도한다 |

필드 종류는 runtime이 그 필드를 해석하는 방법이다.

| 필드 종류 | 해석 | 해제 |
| ---- | ---- | ---- |
| scalar | 폭과 부호, 정수·부동소수·bool 구분 | 하지 않음 |
| managed 참조 | 가리키는 값의 descriptor를 따라간다 | release |
| unmanaged 포인터 | 따라가지 않는다 | 하지 않음 |
| 동적 값 | 값에서 descriptor를 찾는다. Boxing된 scalar도 여기에 든다 | release |
| inline 값 | 필드 자리에 다른 struct 값이 펼쳐져 있다. 그 struct의 descriptor를 가리키며, 그 descriptor의 필드가 이 자리부터 이어진다 | 가리키는 descriptor의 해제 정보를 따른다 |

필드 이름이 없는 compiler 소유 값은 필드 이름 없이 필드 종류만 가진다.

Inline 값 필드는 값의 모양을 보존한다. `String`의 `Leaf`가 `Bytes` 값을 inline으로
담으면, `Leaf`의 descriptor에는 `Bytes` descriptor를 가리키는 필드 하나가 있고 runtime은
그 자리를 `Bytes` 값으로 읽는다. Inline 값의 offset과 크기는 가리키는 descriptor의
필드에서 같은 정렬 규칙으로 정한다. Compiler가 만드는 해제 함수는 inline 값의 managed
leaf를 컴파일할 때 펼쳐 직접 release하므로, 해제가 descriptor를 재귀로 따라가지 않는다.

## IR에서의 표현

Nominal IR에는 descriptor 선언이 없다. Descriptor의 identity는 할당 operation이
가리키는 nominal layout 타입과 variant tag(선언 순서의 variant 위치)의 쌍이다. Inline
값 필드가 가리키는 descriptor의 identity는 그 필드의 layout 타입이다. Source가 선언한 타입의 이름,
필드 이름, variant 이름의 출처는 그 타입의
[nominal 선언](tribute-dialects.md#nominal-선언)이다.

- Nominal layout을 마지막으로 해석하는 target 경계가 descriptor를 소유한다. 이
  경계는 `(layout 타입, tag)`마다 번호와 필드 종류를 정해 module 수준
  `tribute_rtti.layout` 선언으로 남긴다. Native 배열의 descriptor는
  `(adt.array 타입, tag 없음)`이다. `adt.array<core.i8>`의 번호는 이 경계가 정하지
  않고 예약 번호를 그대로 쓴다. 할당 operation(boxed 값의 `adt.struct_new`,
  `adt.variant_new`, native에서 배열을 만드는 [`adt` 배열 operation](tribute-dialects.md#adt-배열),
  강제 위치에서 unboxed 값을 담는 `heap.box_value`)을
  내리는 pass는 번호를 스스로 정하지 않고 이 선언에서 읽어 할당에 새긴 뒤 선언을
  지운다. Native는 RC header의 RTTI index, Wasm은 사용자 struct와 variant 객체의
  첫 필드에 새긴다.
- 번호와 레코드는 nominal 이름이 지워지기 전에 확정된다. 그 아래의 이름 없는
  [structural struct](tribute-dialects.md#nominal-수준과-structural-수준)는
  번호만 다루고 descriptor를 layout 타입에서 다시 찾지 않는다.
- 필드 종류는 target이 의미 타입으로 정한다. Native 해제 정보는 ownership 계획이
  정한 managed 판정을 그대로 쓴다. WasmGC 표현은 ownership 계획이 없으므로 필드 타입에서
  managed 참조와 동적 값을 가린다. 저수준에서 필드의 물리 타입만 보고 다시
  판정하지 않는다.

## Native 배치

Native RC 객체의 header가 descriptor를 가리킨다.

```text
[-8] refcount: u32
[-4] descriptor index: u32
[ 0] payload...
```

- Header의 index 칸은 [RC header](rc.md#object-header)의 RTTI index다. 이 번호가
  RTTI table의 descriptor 레코드를 고르며, 레코드가 release 함수도 담는다. 번호
  배정과 레코드 모양은 [RTTI table](rc.md#rtti-table)이 정한다.
- Structural layout(`mem.struct`)의 필드 타입은 managed 참조와 unmanaged 포인터를
  구분한다. Managed 참조는 `tribute_rt.anyref`, unmanaged 포인터는 `core.ptr`로
  둔다. 둘의 크기와 정렬은 같지만 해제 동작이 다르기 때문이다.

## Wasm 배치

이 절은 WasmGC 표현의 배치다. Linear memory 표현은 [Native 배치](#native-배치)를
따른다.

WasmGC 객체에는 header가 없으므로 객체가 descriptor를 필드로 가진다.

- 사용자 struct와 variant의 GC 타입은 첫 필드에 descriptor를 둔다. 표현은 `i32`
  descriptor index다. Descriptor 레코드는 module이 소유한 table(data segment나
  global 배열)에 둔다.
- Descriptor를 GC struct 참조로 두는 방법도 가능하다. 참조는 table 접근 없이
  레코드를 읽을 수 있지만 필드마다 참조 크기를 쓰고, `i32` index는 native 번호
  체계와 같은 table 모양을 쓴다. 기본은 `i32` index다.
- GC 타입은 structural로 합친다. 필드 표현이 같은 struct와 variant는 같은 GC
  타입이며, runtime identity는 descriptor 필드가 맡는다. 그래서 variant마다 별개의
  GC 타입 index를 둘 필요가 없다.
- Builtin layout(closure, boxing된 scalar)은 지금처럼
  예약 GC 타입을 쓰며, descriptor 필드를 두지 않는다. 이 값들의 descriptor 번호는
  자기 예약 GC 타입 index다. 사용자 struct와 variant의 번호는 예약 GC 타입 index
  범위 다음부터 할당 순서대로 정한다. 단, enum은 처음 할당되는 variant의 순서에서
  선언된 variant 수만큼 연속된 번호를 선언 순서대로 받는다. 따라서 variant의
  선언 위치는 그 번호에서 enum의 첫 번호를 뺀 값이다. 할당되지 않는 variant의
  번호는 비워 둔다. Object로 할당되지 않고 inline 값 필드로만 쓰이는 struct도
  바깥 descriptor가 가리켜야 하므로 번호를 받는다. Descriptor를 모을 때 inline 값
  필드의 layout도 함께 모으며, 그 번호도 할당 descriptor와 같이 처음 나타나는
  순서대로 정한다. Closure를 제외한 builtin layout은 layout마다 필드와
  해제 동작이 하나로 고정되어 있으므로 descriptor도 layout마다 하나다.
- Closure는 capture layout마다 GC 타입이 다르다. Wasm은 해제 정보가 필요 없고
  capture는 runtime 검사 대상이 아니므로, capture layout마다 descriptor를 두지 않고
  모든 closure layout이 closure base의 예약 index를 descriptor 번호로 공유한다.
  Closure 객체에는 descriptor 필드가 없다.
- 배열은 GC array 타입이며 descriptor 필드도 descriptor 번호도 갖지 않는다. Byte
  배열도 그렇다. 소스 언어에 배열 타입이 없으므로 배열은 소스 값으로 출력되거나
  variant 판별을 받지 않고, Wasm은 해제 정보도 필요 없다.

## Variant 판별

어느 variant인지는 값의 descriptor로 판별한다.

- Wasm은 descriptor 필드를 읽어 비교한다. 서로 다른 GC 타입 index에 대한
  `ref.test`로 variant를 판별하지 않는다.
- Native는 RC header의 descriptor index를 읽어 그 variant의 descriptor 번호와
  비교한다. Payload에는 tag 필드를 두지 않고, variant 객체는 자기 필드만 가진다.
- 프로그램이 할당하지 않는 variant는 descriptor 번호가 없으며, 그 variant에 대한
  판별은 두 target 모두에서 항상 거짓이다.
- 값의 variant가 enum 선언에서 몇 번째인지(`adt.variant_tag`)도 descriptor로
  구한다. Wasm은 descriptor 필드에서 enum의 첫 번호를 뺀다. Native는
  [RTTI table](rc.md#rtti-table)에서 그 descriptor 레코드의 `tag_index`를 읽는다.
  두 target 모두 할당 여부와 관계없이 선언 위치를 낸다.
- Variant 판별의 대상은 enum 값이며 null이 아니다. Null 참조에 대한 판별의 동작은
  정의하지 않는다. Target은 참조를 읽다가 fault할 수도, 읽지 않고 거짓을 낼 수도
  있다.

## 불변 조건

- Runtime에 할당되는 모든 값은 descriptor를 가진다. Native에서는 RC header를 가진
  모든 객체, Wasm에서는 모든 사용자 struct와 variant 객체와 builtin layout 값이다.
  예외는 [Wasm 배치](#wasm-배치)가 정한 Wasm 배열 하나다. Inline으로 놓인 값은 자기
  header나 descriptor 필드를 갖지 않고, 바깥 descriptor의 inline 값 필드가 그 모양을
  알린다.
- Descriptor의 필드 종류와 layout 필드의 물리 표현은 일치한다. Managed 참조
  필드는 managed 참조 표현을, scalar 필드는 해당 폭의 scalar 표현을 쓴다.
- Descriptor 번호는 전체 프로그램 컴파일을 전제로 한 프로그램 내부 번호다. 따로
  컴파일한 단위 사이에서 객체가 오가게 되면 번호 대신 descriptor가 스스로를
  설명하는 방식이 필요하다([RTTI table](rc.md#rtti-table)과 같은 전제).
- Layout은 descriptor를 대신하지 않는다. Layout이 같다는 사실로 두 값을 같은
  소스 타입으로 간주하지 않는다.
