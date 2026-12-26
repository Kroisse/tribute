# 직접형 제어와 CPS 효과 처리 파이프라인

이 문서는 직접형 IR을 CPS로 바꾸는 conversion source of truth다. Operation
구조와 verifier 계약은
[tribute-dialects.md](tribute-dialects.md#direct-style-control), pass 순서는
[lowering.md](lowering.md#pipeline-order)를 따른다.

핵심 전략은 **tail-call CPS + evidence-based handler dispatch**이다.
모든 CPS 이전은 proper tail call이며 제어 값을 반환하지 않는다.

## 호출 규약

이 절은 CPS 전략이 source-logical callable에 부여하는 호출 규약을 정한다. 규약은
callable의 ability row, ability 선언의 operation kind, 그리고 callable을 담은
인스턴스가 row 변수에 고정한 class에서 계산되는 값이다. 언어 계약은 ability row와
evidence, 중단 가능성, `become`의 proper tail call만 정하며 규약을 정하지 않는다.

### 규약 단계

함수 effect와 호출 규약은 다음 세 단계로 분류한다.

| Convention | Parameters | Result | Requirement |
| ---------- | ---------- | ------ | ----------- |
| `Direct` | source parameters | source result | closed empty ability row or pure named worker |
| `EvidenceDirect` | evidence + source parameters | source result | `Io` or tail-resumptive `fn` effect |
| `Cps` | evidence + `ContinuationFrame<R>` + source parameters | source result를 직접 반환하지 않음 | general `op`, `Throw`, or another CPS effect |

규약을 합성할 때 `Direct < EvidenceDirect < Cps` 순서로 더 강한 규약이
우선한다.

명시적인 빈 ability annotation `->{}`는 닫힌 빈 ability row를 뜻하므로
`Direct`를 사용한다. Ability annotation을 생략한 함수와 달리 effect-polymorphic하지
않지만, 빈 row 자체는 evidence parameter를 요구하지 않는다.

Ability annotation을 생략한 `fn(...) -> T`의 semantic type은
`fn(...) ->{e} T`다. 열린 row의 간접 호출은 `Cps`지만, 정의에서 concrete residual
effect가 발견되지 않으면 해당 named definition은 별도의 `Direct` worker를 가질 수
있다.

`Io`만 요구하는 함수는 현재 `EvidenceDirect`를 사용한다. Evidence는 전달되지만
`Io` operation을 dispatch하기 위한 handler lookup은 수행하지 않는다. Evidence의
concrete representation과 ambient runtime capability 저장 여부는 backend 구현
세부사항이다. Ambient-only 함수에서 evidence를 완전히 제거하는 최적화는 후속
작업이다.

```text
print_line(ev, message) -> Nil
main(ev) -> Nil
```

`read_line`은 실패 시 `Throw(Error)`를 수행하므로 CPS 규약을 사용한다. 두 번째
인자는 `Done<R>`과 `Dispatch<R>`를 함께 담은 `ContinuationFrame<R>`다
([selection 층](#selection-층)의 기록도 여기에 담긴다). 논리적
ABI에서 함수와 frame의 transfer target의 control result는 `Never`다. Physical
lowering은 이를 empty-result callable과 proper tail transfer로 바꾸며 control carrier를
만들지 않는다.

```text
read_line(ev, frame: ContinuationFrame<String>) -> Never
```

### Row와 호출 규약

Source ability row는 operation 집합이 아니라 **ability identity의 집합**을
기록한다. Semantic function type의 calling convention은 row에 들어 있는 각
ability가 요구하는 convention의 상한으로 결정한다.

```text
requirement({A₁, ..., Aₙ | e})
  = requirement(A₁) ⊔ ... ⊔ requirement(Aₙ) ⊔ requirement(e)

closed empty row `->{}`    → Direct
fn-only or empty ability    → EvidenceDirect
ability containing any op  → Cps
unknown ability             → Cps
tail e                      → 아래 tail 규칙
```

이 ability-level convention bound는 operation declaration의 source `fn`/`op`
kind를 erase하지 않는다. Typechecking이 resolve된 operation에 kind를 저장하고
frontend가 각 `tribute_control.perform.operation_kind`에 이를 복사한다.
`tribute_control_to_cps`는 이를 직접 소비하며 `CallingConvention`, handler-body
analysis, ability-row bound 중 어느 것도 kind를 재구성하거나 변경하지 않는다.

Typechecking과 frontend는 convention을 계산하지 않는다. Function type은 ability
row만 가지며, type 추론과 unification은 convention을 보지 않는다. Frontend가
내보내는 source-logical IR에도 convention이 없다. Convention은 CPS 전략의
[class 특수화 pass](#class-특수화-pass)가 row와 ability의 operation kind에서
계산한다.

Ability annotation 생략은 closed-empty 추론이 아니다.

```text
fn(a) -> b ≡ fn(a) ->{e} b
```

따라서 class로 읽을 수 없는 `e`를 가진 타입을 통한 **간접 호출**은 `Cps`다.

정의와 람다의 convention은 자신의 row에서 위 식으로 계산하며, 본문의 내용으로
바뀌지 않는다. Row의 tail은 다음과 같이 읽는다.

```text
class 변수인 tail                            → 그 인스턴스에 고정된 class(상한이면 상한)
정의 자신의 tail 중 class 변수가 아닌 것      → 요구 없음
매개변수 타입에 나타나지 않는 `body` tail     → 요구 없음
그 밖의 tail                                 → Cps
```

[Class 변수](#row-변수의-convention-class)의 requirement는 인스턴스가
고정한다. Class가 전부 `Cps`인 인스턴스, 곧 특수화하지 않은 정의에서는 class 변수인
tail이 `Cps`를 요구한다.

둘째 줄은 정의 자신의 row tail 중 정의 안의 어떤 callable에도 닿지 않는 것이다.
Annotation을 생략한 정의와 열린 row를 적은 정의가 같다. 그런 tail은 정의의 코드를
바꾸지 않는다. 본문은 tail을 추상 변수로 두고 한 번 검사되므로, 호출하는 쪽이 그
tail에 어떤 ability를 넘기더라도 본문은 그 ability의 operation에 닿지 못한다.
그러므로 effect-polymorphic `add`와 `fn f() ->{e} Int`는 Direct이고,
명시적인 `->{}`도 닫힌 빈 row이므로 Direct다.

셋째 줄은 정의 안의 어느 callable type의 매개변수 타입에도 나타나지 않는
[`body` binder](tribute-dialects.md#row-binder)의 tail이다. 정의의 signature와 본문의 모든 값
type을 보며, 매개변수 타입 안에 중첩된 callable type의 row도 그 매개변수 타입에
나타난 것으로 본다. 판정은 binder마다 정의 전체에서 한 번 하므로, 정의 안에서 그
tail의 callable을 만드는 쪽과 부르는 쪽이 같은 class를 읽는다. 이렇게 읽어도
되는 것은 매개변수성 때문이다.

- `body` binder는 정의의 scheme이 양화하지 않으므로 호출자가 그 자리에 row를
  넘기지 않는다. 그 tail을 row에 가진 값은 정의 안의 람다이거나, 그 tail을 row
  인자로 받은 참조나 그 tail의 값이 돌려준 것이다. 그 값들은 tail을 추상 변수로
  두고 만들어졌으므로 그 tail을 통해 어떤 ability의 operation에도 닿지 못한다.
- Tail의 정체를 잃는 자리는 매개변수뿐이다. 그 값의 매개변수 자리에 넘긴 인자는
  그 tail을 추상 변수로 두고 만들어지지 않았으므로 그 row의 operation에 닿을 수 있으며,
  그 인자를 받은 값이 다시 돌려주는 callable도 그렇다
  ([지역 람다의 양화와 인스턴스화](tribute-dialects.md#지역-람다의-양화와-인스턴스화)).

그래서 매개변수 타입에 나타나는 `body` tail은 마지막 줄에 든다. 마지막 줄에는 ability
인자에 나타난 tail, 매개변수 타입에 나타나는 `body` tail, 그리고 정의 자신의 row가
아닌 자리에 적은 열린 row의 tail 중 class 변수가 아닌 것이 들어간다. 정의 자신의 tail이라도
[여러 tail의 합집합](tribute-dialects.md#tail의-합집합)인 것은 source를 통해 callable에 닿고,
본문이 없는 정의의 tail은 본문이 무엇에 닿는지 알 수 없으므로 둘 다 마지막 줄에
들어간다.

정의가 `Cps`가 아니면 그 row에는 `op`를 가진 ability도 `Cps`로 읽는 tail도 없다.
본문의 `handle`, `resume`, `Cps` 호출은
[값 delimiter](#값-delimiter) 안에서 실행한다. 호출자의 convention은
호출 대상의 본문 때문에 달라지지 않는다. 그런 정의도 frame을 넘겨받는 이전을 위해
[`Cps` 진입 본문](#cps-진입-본문)을 따로 가질 수 있으며, 이는 정의의 row와 type을
바꾸지 않는다.

`let`으로 묶인 람다도 같은 규칙을 따른다
([`let`에 묶인 람다](#row-변수의-convention-class)).

여기서 `Cps`는 source result를 직접 반환하지 않고 ContinuationFrame의 `Done<R>`으로
전달한다는 논리적 convention이다. Lowering은 `core.never`를 empty-result proper tail
transfer로 바꾸며 대체 carrier를 선택하지 않는다.

따라서 `fn`과 `op`를 함께 선언한 ability는 함수 ABI를 정할 때 `Cps`로
분류한다. 이는 안전한 **ability 단위 상한**이다. 다만 CPS 함수 안에서도 개별
`fn`으로 선언된 operation 호출은 `tr_dispatch_fn`을 통한 evidence-direct fast path를
사용할 수 있다. 함수 표현을 결정하는 상한과 operation call-site의 dispatch
최적화는 서로 다른 결정이다.

Operation 종류를 source ability row에 기록하는 대안은 채택하지 않는다. 예를 들어
`{State::get}`과 `{State::get, State::set}`을 서로 다른 effect로 만들면 이 차이가
함수 타입, effect polymorphism, subtyping, 간접 호출 및 별도 컴파일 단위의 ABI에
모두 관여해야 한다. 내부 calling-convention 정보로만 operation 집합을 추적하면
간접 호출에서 실제 callee가 더 강한 convention을 요구할 수 있으므로 sound하지 않다.

Source ability row는 ability 단위로 유지한다. Operation별 precision을 숨은 ABI
metadata로 도입하지 않는다. Open-row indirect call은 보수적인 `Cps`를 사용하고,
named definition의 worker convention은 검사된 metadata에서 별도로 계산한다.

### Row 변수의 convention class

Ability row는 타입 인자처럼 치환하지 않는다. Row의 내용은 실행 중 evidence로
전달한다. 특수화하는 것은 row 변수가 요구하는 calling convention뿐이며, 이를 그
변수의 **convention class**라 한다. Class는 기존 순서
`Direct < EvidenceDirect < Cps`의 세 값 중 하나다.

**Class 변수.** 정의의 스킴이 양화한 row 변수 중 그 class가 정의의 코드를 바꾸는
것이 class 변수다. 다음 가운데 하나에 해당하는 변수이며, 순서는 스킴의 row binder
순서를 따른다.

- 매개변수 타입이나 결과 타입에 포함된 함수 타입의 row tail, 또는 그 타입에 포함된
  nominal 타입의 [row 인자](types.md#row-매개변수)의 tail
- 본문의 람다나 지역 callable 타입의 row tail
- 본문이 참조하는 정의의 class 변수 자리나, 그 정의의 자기 tail 중 `Cps`로 읽는
  자리에 넘기는 row의 tail
- 본문이 `let`에 묶인 람다의 row 변수 자리에 넘기는 row의 tail

결과 타입의 함수 타입도 정의의 코드를 바꾼다. 정의가 돌려주는 callable이 채울 수
있는 [convention entry](tribute-dialects.md#convention-entry)가
그 row의 class에 달려 있고, 호출한 쪽은 그 결과를 자기가 고정한 row의 class로
부르기 때문이다. 이름 붙은 함수를 그대로 돌려주는 정의는 본문에 람다가 없어도
이 조건으로 class 변수를 가진다.

셋째 조건의 `Cps`로 읽는 자기 tail은 참조되는 정의의 row tail 중 class 변수가 아니면서
[tail 규칙](#row와-호출-규약)의 마지막 줄에 드는 것이다. 본문이 없는 정의의 tail,
ability 인자에 나타난 tail, 여러 tail의 합집합이 그렇다. 그런 정의는 호출자가 그
자리에 넘긴 row의 evidence를 받는다. 그래서 그 자리에 자기 tail을 넘기는 정의는 그
tail의 class에 따라 evidence를 받고 넘기는 코드가 달라지며, 그 tail을 요구 없음으로
읽을 수 없다.

셋째 조건은 참조되는 정의의 class 변수에 의존하므로, 모든 정의에 대한 최소
고정점으로 정한다. 정의 자신의 row에만 나타나는 tail도 이 조건으로 class 변수가 될
수 있다.

정의의 signature나 본문에서 ability 인자 안에 나타나는 row 변수는 class 변수가
아니다. Ability instance identity가 그 row를 포함하므로, handler와 perform 지점이
같은 callable convention을 보아야 한다. 이런 변수의 class는 항상 `Cps`다.

Compiler가 생성하는 정의도 같은 규칙을 따른다. 필드의 `modify`는 callback의 row
변수를 class 변수로 가진다. 본문이 없는 정의, 곧 extern과 intrinsic 선언은 ABI가 하나인 외부 symbol이므로
class 변수를 갖지 않는다.

**`let`에 묶인 람다.** 지역 스킴이 양화한 row 변수의 class는 사용처마다 row
인자에서 계산한다. IR에서 그 row 인자는 사용처의
[`instantiate`](../crates/tribute-ir/src/dialect/tribute_control.rs)가
가진다. 람다의 본문과 class 읽기는 [convention entry](tribute-dialects.md#convention-entry)를
따른다. 사용들이 binder에 서로 다른 class를 넘겨도 값을 나누지 않고 그 binder를
상한으로 읽는다. 본문마다 본문의 참조를 그 읽기로 읽으므로, 본문이 참조하는 정의도
본문마다 따로 인스턴스를 고른다. 다른 지역 람다의 본문 안에 있는 사용처는 그 람다의 본문이
정해진 뒤에 계산한다.

**Class 인자.** 참조 지점의 class 인자는 참조가 넘기는 row 인자(`row_args`)에서
계산한다. Callable 타입에서 역추론하지 않는다. Class 인자는 정확한 class이거나
상한이다([class 읽기](tribute-dialects.md#convention-entry)).

```text
class({A₁, ..., Aₙ})     = requirement(A₁) ⊔ ... ⊔ requirement(Aₙ)
class({A₁, ..., Aₙ | e}) = 위 값 ⊔ class(e)

class(e) = 참조를 포함한 인스턴스가 e에 고정한 class   (e가 그 인스턴스의 class 변수)
         = 참조를 담은 본문이 e를 읽는 class          (e가 람다가 양화한 local binder)
         = Direct                                       (e가 매개변수 타입에 나타나지 않는 body binder)
         = Cps                                          (그 밖의 row 변수)
```

`requirement`는 ability 단위의
[convention bound](#row와-호출-규약)다. 합에 상한이 섞이면 결과도 상한이며, 정확한
부분만으로 같은 class가 되면 정확한 class다.

**인스턴스.** 인스턴스 key는 `(정의, class 인자, 진입)`이며, 같은 class라도 정확한
것과 상한은 다른 인자다. 진입은 row가 정한 convention 그대로이거나 `Cps`이고,
[`Cps` 진입 본문](#cps-진입-본문)이 `Cps` 진입을 요구한다. 타입 인자는 frontend의 타입
특수화가 이미 정의 하나로 만들어 두었으므로 key의 정의가 그것을 대신한다. Class
인자가 모두 `Cps`인 인스턴스는 class 특수화가 없는 정의와 같은 convention과 이름을
가진다.

Root `main`은 참조 없이 존재하는 인스턴스다. 그 row를 instantiate하는 호출자가
없으므로 tail은 비어 있고, class 변수는 모두 `Direct`로 고정한다.

**인스턴스 안에서의 규칙.** 인스턴스는 class 변수에서 class로 가는 표를 가진다.
Class 특수화 pass가 row의 convention을 계산할 때 tail이 표에 있으면 그 class를 쓰고,
없으면 열린 row의 규칙대로 `Cps`를 쓴다. 매개변수의 callable 타입, 그 callable의 호출,
인스턴스 자신의 worker convention이 모두 이 표를 따른다. 표의 class가 상한이면 호출과
worker convention은 그 상한을 쓰고, 그 row로 만드는 callable은 하한부터 상한까지
본문이나 entry 대상을 둔다. 따라서 호출자가 넘긴 callable의 convention과 인스턴스가
기대하는 convention이 class 인자에서 함께 정해진다.

Class 특수화는 row를 스킴이나 metadata에 치환하지 않는다. 호출의 evidence 선택은
typechecking이 원래 정의에 대해 계산한 것을 그대로 물려받으며 다시 계산하지 않는다.
Evidence를 받지 않는 convention의 호출에는 선택을 싣지 않는다.

Class 인자는 정확한 class 셋과 상한 둘(`EvidenceDirect` 이하, `Cps` 이하)뿐이고
진입은 둘뿐이므로 class 변수가 `n`개인 정의의 인스턴스는 최대 `2·5ⁿ`개다. 재귀가
새 class 인자를 만들어도 이 한도 안에서 고정점에 도달한다.

### Class 특수화 pass

Class 특수화는 CPS 전략의 첫 pass이며 `tribute_control` 적법화 바로 앞에서 실행한다.
입력은 frontend가 내보낸 class 없는 source-logical IR이다. 타입 인자마다 정의 하나,
row와 [row binder](tribute-dialects.md#row-binder), 참조의 `row_args`, 지역 람다의
[`quantified_rows`와 `instantiate`](tribute-dialects.md#지역-람다의-양화와-인스턴스화)를 가지며
`func_sig`에 convention이 없다. 그 앞에서 결과를 아무도 쓰지 않는 순수 operation을
지우므로, 쓰이지 않는 함수 참조는 인스턴스를 요구하지 않는다. Pass는 다음을 한다.

- 위 규칙으로 정의마다 class 변수를 정하고, root `main`과 참조의 class 인자에서 필요한
  인스턴스를 모은다.
- 정의를 인스턴스마다 `tribute_cps.func`로 복제한다. Class 인자가 모두 정확한 `Cps`가 아닌 인스턴스의 이름은 정의
  이름 뒤에 `$9`와 class 변수마다 `D`(`Direct`), `E`(`EvidenceDirect`), `C`(`Cps`) 한
  글자를 붙인 것이다. 상한은 소문자 `e`(`EvidenceDirect` 이하)와 `c`(`Cps` 이하)로
  적는다. 타입 인자 조각은 숫자로 시작하지 않으므로 이 접미사와 섞이지
  않는다. Row가 정한 convention이 `Cps`가 아닌데 진입이 `Cps`인 인스턴스의 이름은
  그 뒤에 `$7`을 더 붙인 것이다. 참조는 자기 class 인자와 진입의 인스턴스를
  가리키도록 바꾼다. 이름은 인스턴스를 구별할 뿐이다. 인스턴스의 convention은
  `tribute_cps.func`가 선언한 값으로만 읽고, `Cps` 진입 인스턴스는 같은 정의와 class
  인자의 row 진입 인스턴스 이름을 `entry_of` 속성으로 선언한다. 반대로 `Cps` 진입
  인스턴스가 있는 row 진입 인스턴스는 그것을 `cps_entry` 속성의 symbol 참조로
  선언한다.

  ```text
  map$Int$Bool + [Direct]          → map$Int$Bool$9D
  map$Int$Bool + [EvidenceDirect]  → map$Int$Bool$9E
  map$Int$Bool + [Cps]             → map$Int$Bool
  apply_twice + [Direct]           → apply_twice$9D
  apply_twice + [Direct], Cps 진입 → apply_twice$9D$7
  ```

- 인스턴스 안의 람다마다 [convention entry](tribute-dialects.md#convention-entry)를 정해
  `tribute_cps.lambda`로 바꾼다.
  1. [본문 규칙](tribute-dialects.md#convention-entry)이 정하는 class마다 본문 하나를 둔다. 본문은
     그 class로 다시 읽은 람다 본문의 복사이며, 그 안에서 row를 양화하는 람다는
     정의의 binder 목록 끝에 새 `local` binder를 받는다.
  2. 본문이 없는 convention entry는 더 약한 본문을 부르는 adapter나 trap entry로 채운다.
     [`Cps` 진입 본문](#cps-진입-본문)의 조건에 맞는 람다는 본문을 더 두지 않고
     `cps_entry`를 선언한다.
  3. 람다 op, 결과 값, `instantiate`는 하나로 남으므로 사용처를 다시
     연결하지 않는다. 같은 class를 고르는 사용들이 양화한 binder에 서로 다른 class를
     넘겨도 값을 나누지 않으며, 그 본문은 binder를 상한으로 읽는다. 복사한 본문은
     바깥 값을 그대로 참조한다.
  4. 본문 안의 사용이 바깥 람다에 새 class를 고를 수 있으므로, 새 본문이 없을 때까지
     지역 class를 다시 정한다. 람다마다 본문은 셋을 넘지 않으므로 이 반복은 끝난다.
- `func_ref`마다 그 정의와 class 인자의 `tribute_cps.func_table`을 가리키는
  `tribute_cps.func_ref`로 바꾼다. Table은 정의와 class 인자마다 하나만 만들며, 그
  이름은 그 class 인자의 인스턴스 이름 뒤에 `$8`을 붙인 것이다. Table은
  [함수 참조](tribute-dialects.md#convention-entry) 규칙이 정하는 class마다 대상 인스턴스를
  `row_args`의 class 인자로 정하고, 그 인스턴스들을 인스턴스 수집에 더한다.
- 간접 이전을 `tribute_cps.call_indirect`와 `tribute_cps.tail_call_indirect`로 바꾸며
  [convention을 갖는 자리](tribute-dialects.md#convention과-class-특수화)에
  convention을 쓴다. 정의 자신의 convention은 [tail 규칙](#row와-호출-규약)으로 읽는다.

참조되지 않게 된 정의는 pass가 지우지 않으며, 뒤따르는 참조되지 않는 정의 제거가
지운다. Pass의 결과는 convention을 가진 callable이 모두 `tribute_cps` operation인
source-logical IR이고, 적법화는 이 IR만 받는다.

### `fn` arm 호출 검사

[abilities.md](abilities.md#fn-operation-handler)의 `fn` arm 규칙 가운데 인스턴스에서야
드러나는 위반은 class 특수화가 인스턴스를 만든 뒤, 적법화 전에 검사한다. Row 인자가
닿는 인스턴스가 이 pass에서 처음 생기기 때문이다. 판정 기준은 그 규칙의 row 조건이며,
pass가 정한 convention이 아니다. Arm의 정의에 드러나는 위반은 typechecking이 거부한다.
검사 대상은 arm의 종류가 `fn`인 arm이며, `op`으로 선언된 operation을 처리하는 `fn` arm도
같은 검사를 받는다.

- 검사 대상은 참조되지 않는 정의 제거와 같은 root, 곧 root `main`, `_start`, 외부
  ABI를 가진 정의, runtime 함수, 함수 밖의 operation이 참조하는 정의에서 참조로 닿는
  인스턴스다. Root가 없는 compile은 이 검사를 하지 않는다.
- 한 정의에서 복제된 인스턴스 여럿이 같은 호출에서 위반하면 그 호출을 한 번
  보고한다. 특수화가 정의마다 만드는 class가 모두 `Cps`인 인스턴스는 그 class로
  참조될 때만 검사한다.
- 인스턴스마다, class 변수와 같은 조건으로 고른 binder에 그 인스턴스가 넘기는 row가
  `op`를 선언한 ability를 담는지를 class와 같은 방식으로 계산한다. `ability_arg`
  binder도 이 조건으로 고르고, `local` binder는 본문마다 그 본문을 고른 사용의
  `instantiate`가 넘기는 row로 읽는다. 선언을 읽을 수 없는 ability는 `op`를 선언한
  것으로 본다.
- [abilities.md](abilities.md#fn-operation-handler)의 tail 예외 가운데 `body`
  tail은 [tail 규칙](#row와-호출-규약)대로 읽는다. 정의 안의 어느 매개변수 타입에도
  나타나지 않는 `body` tail은 ability를 더하지 않고, 나타나면 `op`를 선언한 ability를
  담을 수 있다고 본다. 그 자리의 인자는 tail을 추상 변수로 두고 만들어지지 않았고,
  IR의 값 type은 인자의 row를 그 tail에 적지 않기 때문이다. Callee 값 type의 매개변수
  타입에 나타나는 tail은 정의 안의 매개변수 타입에도 나타나므로, 이 판정은 callee 값
  type만 보는 것보다 보수적이며 class 특수화와 같은 class를 읽는다.
- 직접 호출은 callee 인스턴스의 row를, 간접 호출은 callee 값 type의 row를 이 표로
  읽는다. Arm 안의 `handle` body에 있는 호출은 그 row에서 둘러싼 `handle`들이 처리하는
  label을 뺀다. 남은 row가 `op`를 선언한 ability를 담으면 위반이다.
- Arm 안의 lambda 본문은 검사하지 않는다. Lambda는 호출될 때 그 호출의 row로
  검사된다. 안쪽 `fn` arm은 따로 검사하고, 안쪽 `handle`의 completion과 `op` arm은
  바깥 arm의 일부로 검사한다.

이 검사가 받아들인 호출의 convention은 `Cps`가 아니다. `fn` arm은 continuation frame
없이 실행되기 때문이다. 검사가 ability를 더하지 않는 class 없는 tail은 정의 자신의
tail 가운데 어떤 callable에도 닿지 않는 것과 매개변수 타입에 나타나지 않는 `body`
tail이며, [tail 규칙](#row와-호출-규약)이 둘 다 요구 없음으로 읽으므로 convention을
강하게 하지 않는다. 매개변수 타입에 나타나는 `body` tail은 `op`를 선언한 ability를
담을 수 있다고 보므로 그 tail을 거치는 호출은 검사를 통과하지 못한다. 그래서
`body` tail을 거치는 호출 가운데 검사가 받아들인 것은 class 특수화가 `Cps`로 읽는
tail을 거치지 않으며, 만드는 쪽과 부르는 쪽이 같은 class를 읽으므로 값의 trap entry에
들어가지 않는다. Class 특수화가 `Cps`로 읽는 `ability_arg` tail을 거치는 호출도 검사를
통과하면, class 특수화는 그 호출을 `Cps`가 아닌 convention으로 부를 수 있어야 한다.

위반은 그 호출의 source 위치를 가진 컴파일 에러다. 진단은 arm이 처리하는 operation과
callee가 닿는 `op` ability를 밝힌다. 그 ability가 인스턴스의 row 인자에서 오면, 진단은
그 ability를 row 인자에 넣은 참조를 보조 위치로 가리킨다. 그 row 인자의 ability가 다시
참조하는 쪽 인스턴스의 row 인자에서 오면 그 row 인자를 정한 참조를 같은 방식으로
따라간다. 복제된 인스턴스들의 같은 호출은 한 진단으로 합치고, 각 인스턴스의 참조를
모두 가리킨다.

<!-- markdownlint-disable-next-line MD033 -->
<a id="direct-style-control-boundary"></a>

## 직접형 호출 대상과 제어 경계

모든 ability operation invocation은 typechecking이 확정한
`operation_kind = "fn" | "op"`를 가진 `tribute_control.perform`이다. 일반 callable은
frontend에서 `tribute_control`의 `func`, `lambda`, `func_ref`, `call`,
`call_indirect`, `return`을 사용하고, class 특수화 뒤에는 `func`, `lambda`,
`func_ref`, `call_indirect`가 [`tribute_cps`](tribute-dialects.md#convention과-class-특수화)
operation이 된다. Operation kind는 typechecking 결과이고 callable convention은
[row에서 계산한 값](#row와-호출-규약)이며, frontend나 conversion이 body 형상에서
추론하거나 재분류하지 않는다.

```text
Direct < EvidenceDirect < Cps
```

Ability row, convention 순서, 실행 region 내부의 ANF invariant는 바뀌지 않는다.

Callable의 convention은 그 row만으로 정해진다
([convention bound](#row와-호출-규약)).
본문에 `handle`이 있는지, 무엇을 호출하는지는 convention을 바꾸지 않는다. `Cps`가
아닌 callable 안에서 CPS 제어가 필요한 계산은 [값 delimiter](#값-delimiter) 안에서
실행하며, 그 결과는 일반 값이다. Row가 정한 것보다 강한 convention으로 실행되는
본문은 [`Cps` 진입 본문](#cps-진입-본문)뿐이며, 이는 일반 호출의 convention을 바꾸지
않는다.

### `Cps` 진입 본문

Row가 `Direct`나 `EvidenceDirect`를 정하는 정의와 source 람다는 그 convention의
본문에 더해 **`Cps` 진입 본문**을 가질 수 있다. `Cps` 진입 본문은 같은 source 본문을
`Cps` flow로 적법화한 것이다. Evidence와 `ContinuationFrame<R>`를 받고 결과를 그
frame의 `Done<R>`로 넘기며, 본문의 `handle`, `resume`, `Cps` 호출은
[값 delimiter](#값-delimiter) 없이 받은 frame 위에서 실행한다. Row와 class 읽기는
그대로이므로 본문이 수행한 `op`는 여전히 본문 안의 handle이 모두 처리하고, 받은
frame의 `Dispatch<R>`에 닿는 operation은 없다.

여기서 **flow**는 한 convention으로 적법화되는 실행 단위다. `Cps` flow는 `Cps`
callable의 본문, `Cps` 진입 본문, 그리고 값 delimiter의 region이다. `Direct`나
`EvidenceDirect` callable 안에 있는 handle의 body, `op` arm, `do` arm은 delimiter의
region에 속하므로 `Cps` flow다. `fn` arm은 어느 callable 안에서든 operation의 결과를
수행한 지점으로 돌려주는 `EvidenceDirect` flow다. 람다의 **자기 flow**는 그 본문에서
안쪽 람다의 본문을 뺀 부분이다. 안쪽 람다의 본문은 따로 들어오는 callable이기 때문이다.

`Cps` 진입 본문은 [proper tail transfer](#source-proper-tail-call의-적법화)가 frame을
넘길 대상이 값을 반환하는 callable일 때 필요하다. 값을 반환하는 본문을 일반 호출한 뒤
`Done<R>`로 넘기면, 그 본문이 다시 delimiter를 열고 그 안의 arm이 `become`으로 이어질
때마다 native frame이 쌓이기 때문이다.

- **Named 정의:** `Cps` flow 안의 source `become`이나
  [frame을 넘기는 body 결과 호출](#frame을-그대로-넘기는-자리)이 가리키는 인스턴스가
  `Cps`가 아니면, 그 이전은 같은 정의와 class 인자의 `Cps` 진입 인스턴스를 대상으로
  한다. 진입 인스턴스의 본문도 `Cps` flow이므로 이 요구는 그 본문의 `become`과 body
  결과 호출을 따라 이어진다.
- **람다:** 더 약한 본문만 가지는 람다는 module에 아래의 값에 frame을 넘기는
  이전이 있고 가장 강한 본문의 자기 flow에 frame을 넘기는 operation이 있을 때
  `Cps` 진입 본문을 가지며, 그것이 람다의 `Cps`
  [convention entry](tribute-dialects.md#convention-entry)다. Frame을 넘기는
  operation은 source tail transfer(`tail_call`, `tail_call_indirect`), `handle`,
  `resume`이다. 람다의 `Cps` 진입 본문은 따로 쓰인 본문이 아니다.
  `tribute_cps.lambda`가 `cps_entry`로 선언하면 legalization이 가장 강한 본문을
  그 본문의 convention으로 한 번, `Cps` flow로 한 번 변환한다. 두 변환은 자기
  flow에서만 다르다.
  - 자기 flow의 `tribute_control.tail_call`은 본문의 convention에서 고른 인스턴스를
    가리킨다. 그 인스턴스가 더 약하고 본문이 있으면 `Cps` 진입에서는 그 인스턴스가
    `cps_entry`로 선언한 `Cps` 진입 인스턴스로 들어간다. Class 특수화는 두
    인스턴스를 모두 만든다.
  - 자기 flow의 `tribute_cps.tail_call_indirect`는 본문의 convention에서 읽은
    convention을 선언하고, `Cps` 진입에서는 `Cps` flow의 규칙대로 callee의 `Cps`
    entry로 들어간다.
  - `handle`과 `resume`은 어느 변환에서든 자기가 놓인 flow의 규칙을 따른다.
  - 본문 안의 람다는 두 변환에서 같은 람다다. Entry 함수는 한 번만 만들어지고
    ([논리적 CPS 적법화](#논리적-cps-적법화)), 각 변환은 자기 capture로 closure만
    만든다. 그래서 람다가 겹쳐도 entry 함수의 수는 람다 수에 비례한다.

  그 밖의 람다의 `Cps` entry는 가장 강한 본문을 부른 뒤
  결과를 `Done<R>`로 넘기는 adapter다. 그 본문을 지나 이어지는 반복은 본문의 일반
  호출을 거친다. 일반 호출은 어느 본문에서든 proper tail transfer가 아니며, `Cps`
  진입 본문 안의 `Cps` 호출도 suffix frame을 남기므로
  ([frame을 그대로 넘기는 자리](#frame을-그대로-넘기는-자리)) adapter는 반복의 공간
  보장을 바꾸지 않는다.
- **함수 참조:** module에 값에 frame을 넘기는 이전이 있으면 `func_ref`의 `Cps`
  convention entry는 `Cps` 진입 본문이다. 그때 `func_table`의 `Cps` 대상은 가장 강한
  대상의 `Cps` 진입 인스턴스다. 그런 이전이 없으면 `Cps` 대상을 두지 않으며, `Cps`
  entry는 가장 강한 대상을 일반 호출하는 adapter다.
- **본문이 없는 정의:** `extern` 정의와 compiler intrinsic은 `Cps` 진입 본문을 갖지
  않는다. 이들의 `Cps` entry는 일반 호출 뒤 `Done<R>`로 넘기는 adapter다. 본문이
  없는 정의는 handle을 설치하거나 `become`하지 않으므로 그 호출이 더하는 native
  깊이는 호출 한 번이다.

**값에 frame을 넘기는 이전**은 source `tail_call_indirect`와
[frame을 넘기는 body 결과 호출](#frame을-그대로-넘기는-자리)인 `call_indirect`다.
Callable 값의 `Cps` entry에 flow의 frame을 그대로 넘기는 자리는 이 둘뿐이고,
그 밖의 `Cps` 간접 호출은 suffix frame을 만든다. Class 특수화는 빌드 전체를
[하나의 module](linking.md#compilation-unit)로 보므로, 이런 이전이 없는 module에서는
어떤 값의 `Cps` entry도 frame을 넘겨받지 않으며 그 entry가 adapter여도 반복의 공간
보장은 바뀌지 않는다. 판정은 source 이전의 operation 종류와 자리만 읽는다.
`tail_call_indirect`의 flow는 인스턴스와 본문마다 다르므로 flow를 읽지 않고 모두
센다. 그래서 판정은 class 특수화 앞의 IR과 그 뒤의 IR을 같은 방식으로 읽고, 특수화와
그 검사가 같은 판정(`tribute_cps::hands_frames_to_values`)을 쓴다. 특수화 뒤의
참조되지 않는 정의 제거가 그런 이전을 담은 정의를 지울 수 있으므로, 검사는 이전이 남은
module에서 `cps_entry` 선언과 진입 인스턴스가 있는지만 확인하고, 이전이 없는 module의
그것들은 거부하지 않는다. 선택 사항이 되는 것은 조건에 맞는 람다의 선언뿐이다. 가장
강한 본문의 자기 flow가 frame을 넘기지 않는 람다의 `cps_entry`는 어느 module에서든
거부한다. `cps_entry`를 선언한 람다의 자기 flow에 있는 `tail_call`의
callee는 어느 module에서든, 더 약하고 본문이 있으면 `cps_entry`를 선언해야 한다.

Frame을 넘기는 body 결과 호출을 뺀 일반 호출은 flow와 관계없이 row가 정한
convention의 인스턴스를 부르며 `Cps` 진입을 요구하지 않는다. `tribute_cps.func`의
convention은 그 row와 class 인자가 정한 convention이거나 `Cps`이고, 검증은 그 밖의
값을 거부한다.

Local lambda의 convention도 typechecking이 확정한 ability row에서 계산한다. Lambda
본문은 닫힌 빈 accumulator로 검사하고, 본문이 남긴 open row 또는 lambda를
검사한 callable context의 open tail만 callable type에 남긴다. 본문이 요구한
ability는 row에 남으며 그 ability의 convention lower bound를 적용한다. Row의 tail은
람다를 둘러싼 정의의 [convention class](#row-변수의-convention-class)로
읽는다. `let`에 묶인 람다가 양화한 tail은 그 binding의 class로 읽는다. Class가 없는
tail만 `Cps`를 요구한다.

한 람다 식은 쓰이는 convention마다
[convention entry](tribute-dialects.md#convention-entry)를 가진다. 이는
이미 생성된 Cps 값을 Direct로 cast하는 것이 아니다. Named callable은 정확한
target identity를 가진 `func_ref`의 convention entry로 각 convention의 자리에
들어가며, 그 entry를 채우는 규칙은 [함수 참조](tribute-dialects.md#convention-entry)가 정한다.

Lambda capture는 [capture 규칙](tribute-dialects.md#convention-entry)을 따른다. Named
reference를 새 `func_ref`로 대체하여 쓰이지 않게 된 값은 capture되지 않고, 남는
값은 lexical scope와 dominance를 유지하여 중복 없이 전달한다. 이 변환은 RHS
평가를 복제하거나 resumption을 운반하는 lambda의 affine 경로를 늘려서는 안 된다.

Source 타입 검사는 정확한 equality, `Never` 표현식의 방향성 있는 제거, 공통 source
결과 추론을 구별한다. 분기의 answer를 맞추기 위해 정상 source 값을 `Never`로
cast해서는 안 된다. 실제 source `Never` operation의 결과 타입과 재개할 수 없다는
의미는 그대로 보존한다. 이 표현식 규칙은 logical CPS의 `core.never` 결과나
target이 담당하는 물리적인 빈 결과 표현을 변경하지 않는다.

### Source proper tail call의 적법화

Source `become`인 [`tribute_control.tail_call`](../crates/tribute-ir/src/dialect/tribute_control.rs)과
`tribute_cps.tail_call_indirect`는
`tribute_control_to_cps`가 모든 convention 조합에서 proper tail transfer로 바꾼다.
Source `become`은 [evidence 선택](tribute-dialects.md#evidence-선택-속성)을 갖지
않으므로 이전은 caller의 evidence를 그대로 넘긴다.
이전의 형태는 `become`이 놓인 [flow](#cps-진입-본문)의 convention이 정한다. Callee의
ability row는 flow의 row에 포함되므로 row가 정한 callee convention은 flow보다 강하지
않다(`Direct < EvidenceDirect < Cps`).

- **값을 반환하는 flow** (`Direct`/`EvidenceDirect`): callee도 값을 반환한다. Named
  target은 `func.tail_call`, callable value는 `func.tail_call_indirect`가 된다.
  Hidden evidence operand는 `CallableAbi` 순서로 넣는다.
- **`Cps` flow와 named callee:** 새 suffix frame을 만들지 않고 flow의
  `ContinuationFrame<R>`를 그대로 넘긴다. 대상은 callee의 `Cps` 인스턴스이고, row가
  정한 convention이 `Cps`가 아니면 그 `Cps` 진입 인스턴스다. 호출 결과의
  continuation은 flow의 continuation이다.
- **`Cps` flow와 callable value:** 값의 `Cps` convention entry로 flow의 frame을 그대로
  넘긴다. Callee type을 읽은 class가 더 약해도 `Cps` entry로 들어간다. 그 entry가
  본문이면 이 이전은 native frame을 남기지 않는다. [자기 flow](#cps-진입-본문)가
  frame을 넘기지 않는 람다의 adapter이면 더하는 native 깊이는 adapter가 본문을 부르는 호출 한 번이다.
- **`Cps` flow와 본문이 없는 callee:** callee를 일반 호출한 뒤 결과를 flow의
  `Done<R>`로 proper tail transfer한다. 더하는 native 깊이는 그 호출 한 번이다.

Flow의 frame은 `Cps` callable과 `Cps` 진입 본문에서는 받은 frame이고, 값 delimiter의
region에서는 delimiter의 frame이다. Handle의 `op` arm과 `do` arm에서는 그 handle의
exit frame이며, [꼬리 위치의 handle](#frame을-그대로-넘기는-자리)에서는 handle을 감싼 flow의
frame과 같다. `fn` arm은 `EvidenceDirect` flow이므로 frame을 받지 않는다. 그래서 값을
반환하는 callable의 꼬리 handle에서 arm이 `become`으로 이어지는 반복은 delimiter
하나와 그 frame 하나 위에서 실행된다.

꼬리 위치 structured arm 안의 `become`은 그 operation을 terminal로 만든다. 값을 내는
arm(`scf.yield`)은 operation 뒤에 남은 suffix(감싼 callable의 `return` 또는 바깥 꼬리
arm의 `scf.yield`)를 arm 안으로 복제해 이어 legalize하고, tail call로 끝나는 arm은
그대로 callable을 떠난다. 그래서 legalized operation은 미사용 `core.never` 결과를
가지며, 그 뒤에는 block을 끝내는 `func.unreachable`만 남는다
([block terminator](ir.md#interface와-flag)). Suffix에 넘길 evidence와 `ContinuationFrame<R>`는
arm이 감싼 callable의 것을 그대로 쓴다.

`func_table`이 `Direct`/`EvidenceDirect` entry마다 만드는 entry 함수는
target이 외부 함수 선언이 아니고 target 결과가 entry 결과와 같으면
target을 `func.tail_call`로 부른다. 이 경우 callable value를 통한 `become`은
entry frame을 남기지 않는다. 외부 함수 선언이 target인 entry 함수는 일반 호출 뒤
반환하므로 entry frame 하나가 남는다.

`become`이 아닌 `Direct`/`EvidenceDirect` 호출은 꼬리 위치에 있어도 legalization이
`func.call`과 `func.call_indirect`로 만든다. Target lowering은 최적화로 이 호출을
`func.tail_call`/`func.tail_call_indirect`로 바꿀 수 있다. 조건은 호출 결과가 곧바로
callable의 결과로 반환되어 호출 뒤에 RC 정리를 포함한 operation이 남지 않고, 두
signature가 그 target의 proper tail transfer 조건을 만족하는 것이다. 이 변환은
선택이며 의미를 바꾸지 않으므로 source는 이에 기대지 않는다. Target은 `func.tail_call`과 `func.tail_call_indirect`를
proper tail transfer로 내린다. Native의 호출 규약과 소유권 조건은
[cranelift-backend.md](cranelift-backend.md#꼬리-호출-규약)와
[rc.md](rc.md#proper-tail-ownership-transfer)가 정한다.

<!-- markdownlint-disable-next-line MD033 -->
<a id="pre-cps-callable-shape"></a>

### CPS 변환의 호출 대상 형상

입력 형상은 [tribute-dialects.md](tribute-dialects.md#direct-style-control)의
operation/type 계약을 따른다.
입력은 [`tribute_cps`](tribute-dialects.md#convention과-class-특수화) callable과 남은
`tribute_control` operation이다. Callable 값의
logical type은 source parameter/result만 사용하며 evidence, environment,
`ContinuationFrame<R>`는 아직 없다.

`tribute_control_to_cps`는 closure extraction 전에 전체 callable graph를 하나의
단위로 변환한다:

| Convention | Physical parameter | Result |
| ---- | ---- | ---- |
| `Direct` | 소스 parameter | 소스 result |
| `EvidenceDirect` | evidence 뒤 소스 parameter | 소스 result |
| `Cps` | evidence, `ContinuationFrame<R>`, source parameter 순서 | logical `core.never`, physical empty result |

Parameter 순서는 `CallableAbi`가 정의한다. `ContinuationFrame<R>`는 CPS callable이
전달하는 continuation/control frame이며 `Done<R>`와 handle 층의 `Dispatch<R>`를
함께 보존한다. `Completion<X, R>`와 `ResumeExact<I, R>`는 각각
`(Evidence, ContinuationFrame<R>, X)`와 `(Evidence, ContinuationFrame<R>, I)`를 받아
logical `core.never`로 끝난다. Target signature physicalization 뒤 worker와
continuation은 result vector가 비어 있으며 제어 값을 반환하지 않는다.

Conversion은 먼저 모든 logical callable type, definition, lambda, `func_ref`,
direct/indirect call, return의 대응 관계를 검증하고 physical symbol과 type을
계산한 뒤 함께 rewrite한다:

- `tribute_cps.func`는 `func.func`와 physical `func.func_sig`를 만든다.
- `tribute_cps.lambda`는 본문마다 env-bearing `func.func` entry 함수를 한 번
  만들고, 람다의 자리에는 그 entry들을 담은 `closure.new`와 convention 없는
  `closure.closure`를 만든다. Entry 함수의 signature에는 그 convention의
  `CallableAbi` hidden parameter와 environment가 있고, 본문은 capture를
  `closure.unpack`으로 읽는다. 본문이 없는 더 강한 convention entry의 adapter도
  legalization이 만들어 같은 convention table에 넣는다. 한 source 람다의 closure를
  만드는 자리가 여럿이어도 entry 함수는 하나씩이며, 자리마다 `closure.new`가 그
  자리의 capture를 담는다.
- `tribute_cps.func_table`은 entry마다 env-bearing `func.func`를 한 번 만들고,
  `tribute_cps.func_ref`는 그 entry들을 담은 capture 없는 `closure.new`가 된다.
  Table을 공유하는 참조들은 같은 entry 함수를 쓴다. 대상 인스턴스가 있는 entry는 그
  대상을 부르고, 없는 entry는 같은 채우기 규칙에 따라 adapter나 trap entry다.
  Entry 함수는 그 entry의 convention을 사용하고 필요한 hidden operand와 source
  argument를 대상 physical worker에 전달하므로 named function도 다른 closure와 같은
  entry ABI를 갖는다. 기존 closure lowering은 이 `closure.new`를
  convention table과 closure base 할당으로 바꾼다.
- `Direct`/`EvidenceDirect`의 `tribute_control.call`과
  `tribute_cps.call_indirect`는 각각 physical `func.call`과 `func.call_indirect`가
  된다. `Cps` call은 suffix를 담은 `ContinuationFrame<R>`를 전달하고 named target에는
  `func.tail_call`, dynamic target에는 `func.tail_call_indirect`를 쓴다. Evidence,
  ContinuationFrame과 environment는 `CallableAbi` 순서로 삽입한다. `call_indirect`의
  convention은 그 이전이 가진 convention이며, 변환된 `func.call_indirect`는 callee type과 그
  convention에서 유도한 entry의 exact `signature`를 싣는다. environment는 여기서 아직
  interpose하지 않는다.
- `tribute_control.return`은 `Direct`/`EvidenceDirect`에서 `func.return`이 된다.
  `Cps`에서는 `ability.exit`로 ContinuationFrame의 `Done<R>`에 `value`를 이전하며 뒤에
  `func.return`이나 result가 없다.

이 변환의 출력에서 `ContinuationFrame<R>`는 불투명한 `ability.frame<R>` 타입이다.
Frame을 만들고 소비하는 일은 [추상 frame 표면](#abstract-continuation-frames)의
operation으로만 표현하며, frame의 `Done<R>`/`Dispatch<R>` 구성은
`lower_continuation_frames`가 정한다.

알려진 CPS target으로의 최종 이전은 `func.tail_call`, closure, continuation,
ContinuationFrame의 `Done<R>`처럼 동적인 target으로의 이전은 `func.tail_call_indirect`를 사용한다.
Shared IR의 caller/callee result는 `core.never`이고 target signature의 result
vector는 비어 있어야 한다.
생성한 continuation, `done_k`, handler-dispatch function에도
`tribute.calling_convention = "cps"`를 붙여 target ABI 검증이 semantic role을
식별하게 한다. 이 속성은 [representation/ABI 경계](abi-boundary.md#representationabi-경계)
안에서 소비되며, 경계 이후에는 exact signature와 proper-tail operation만
남는다.

기존 `CallableAbi::interpose_environment`에 따라 extracted lambda entry와 `func_ref`
entry 함수의 최종 parameter 순서는 `Direct`에서 `environment, source...`,
`EvidenceDirect`에서 `evidence, environment, source...`, `Cps`에서
`evidence, environment, ContinuationFrame<R>, source...`다. `call_indirect`도 같은 순서로
environment를 삽입한다.

Closure의 environment index는 entry마다 그 바깥 convention 하나로 정해진다.
`Direct`는 0, `EvidenceDirect`와 `Cps`는 1이다. 생성된 continuation(`Done<R>`,
`Completion<X, R>`, resume, dispatch)도 예외가 아니다. `Completion<X, R>`의 entry는
`evidence, environment, ContinuationFrame<R>, X`이고, evidence가 없는 `Done<R>`의
entry는 `R, environment`다. 따라서 같은 `closure.closure` type의 closure는 같은
convention에서 언제나 같은 entry ABI를 가진다. `closure.closure` type은 convention도
environment index도 기록하지 않는다. Lambda lifting은 `closure.lambda` 본문의 convention에서,
indirect call lowering은 이전이 가진 convention에서, entry 함수는 자기 convention에서
index를 얻는다. Consumer가 arity, parameter type, body shape로 slot이나 hidden
operand를 복원하는 것은 illegal이다.

#### Closure type의 callable

`closure.closure<S>`의 `S`는 closure의 callable 정체성이며 entry ABI가 아니다. 한
closure는 convention마다 다른 entry ABI로 불리므로 `S`에서 hidden parameter를
유도하지 않는다.

- Source callable 값의 `S`는 source parameter와 result를 변환한 `func.func_sig`이며
  evidence, `ContinuationFrame<R>`, environment가 없다. Logical callable type을 변환할
  때 그 자리의 convention을 묻지 않으므로, 매개변수, data field, ability operation
  signature의 callable도 같은 규칙으로 변환한다.
- 적법화가 만드는 continuation(`Done<R>`, `Completion<X, R>`, resume, dispatch)의 `S`는
  그 continuation의 `Cps` entry에서 environment를 뺀 signature다. 이 형상은
  continuation을 만들고 소비하는 operation과 frame layout의 자리가 정하며, 형상만 보고
  continuation임을 판정하지 않는다.
- Entry ABI는 entry를 가진 것이 싣는다. `closure.lambda`는 본문마다 environment를 뺀
  entry signature를 `signatures`에 가지고, entry 함수는 자기 signature를, 간접 이전은
  exact `signature`를 가진다. Closure lowering은 이 signature에 environment를 넣으며 `S`와
  비교하지 않는다.

Environment를 받는 `func.func`는 entry block의 environment 인자에
`bind_name = "__env"` 표식을 단다. 표식은 함수 하나에 하나이고, 그 위치는 함수
convention의 environment index와 같으며, 그 인자의 type은 그 closure의 exact closure
type이다([closure 저장 layout](tribute-dialects.md#closure-저장-layout)). 본문이
없는 선언은 environment를 받을 수 없다. 물리화 검증은 이 표식으로 entry 함수를
알아보고 slot을 대조하며, type이나 arity로 slot을 추측하지 않는다.

생성한 physical definition, `func_ref` entry 함수, direct/indirect call에는 그 정의,
entry, 이전이 가진 convention을 기존 `tribute.calling_convention` attribute로
복사하고, `closure.lambda`에는 본문마다 그 본문의 convention을 `conventions`에 적는다.
Metadata/type/symbol 불일치는 conversion failure이며 hidden operand를 추측하지
않는다. TrunkIR의 `TypeConverter`, function signature conversion, dialect
builder를 재사용하되 `tribute_control` 전용 graph pattern은
`tribute_control_to_cps`가 소유한다.

Operation의 convention은 tribute-ir의 `ConventionBearing` operation interface가
소유한다. 이 interface를 구현하는 `func.func`, `func.call`, `func.call_indirect`,
`func.tail_call`, `func.tail_call_indirect`만 convention을 가질 수 있다.
`closure.lambda`는 본문마다 convention을 `conventions` 목록으로 선언하며 이 interface에
속하지 않는다. `closure.new`는 convention을 기록하지 않으며, entry 목록의 칸이
곧 각 entry의 convention이다. `tribute_cps` operation의 convention은 그 operation이 선언한 속성이며
이 interface에 속하지 않는다. Pass는 attribute key를 직접 읽거나 쓰지 않고 이 interface로 convention을
읽고, 쓰고, 소비한다. Attribute 철자는 tribute-ir의 저장, 출력, 파싱, 검증만 다룬다. 읽기는 convention이 없는
경우와 값이 잘못된 경우를 구분한다.

Legalization 출구 검증과 물리화 입구는 module 전체의 convention을 검증하며, 다음을
거부한다.

- 이 interface를 구현하지 않는 operation에 붙은 convention
- Keyword가 아닌 convention 값
- `closure.lambda` 본문의 convention이나 `closure.new`의 칸이 정하는 convention이 그
  entry 함수의 convention과 다른 경우. Closure type은 convention을 기록하지
  않는다.

같은 legalization에서 각 `tribute_control.perform`을 typecheck된
`operation_kind`에 따라 변환한다. `"fn"`은 suffix를 capture하지 않고
`ability.call`을, `"op"`은 `ability.perform`(source `op -> Never`에는
`ability.abort`)을 만들고, `tribute_control.handle`은 `ability.handle`이 된다.
이 pass는 `effect.dispatch_*`나 `effect.extend`를 만들지 않는다.
이 결정은 `CallableAbi`에 encode하지 않으며 pass가 operation kind를 추론하거나
변경해서는 안 된다.

Root `main`의 조합은 [Root `main`](#root-main)을, external ABI의 물리 계약은
[representation/ABI 경계](abi-boundary.md#representationabi-경계)를 따른다.

### 논리적 CPS 적법화

Shared conversion은 실행 가능한 region 하나를
`convert_region(region, exit_k)`로 lower한다. `exit_k`는 region result를 위한
logical continuation이며 선택된 backend carrier가 아니다. Conversion은
operation을 왼쪽에서 오른쪽으로 소비한다:

- 일반 value operation은 기존 dialect에 남고 그 result는 남은 suffix로 흐른다.
- `tribute_control.call` 또는 `call_indirect`의 convention이 `Cps`이면 현재
  suffix continuation을 공급한다. `Direct`와 `EvidenceDirect` call result는
  일반 suffix로 흐른다.
- `tribute_control.perform`은 검증된 `operation_kind`만으로 분기한다. `"fn"`이면
  suffix를 capture하지 않고 `ability.call`을 만들며 반환된 operation result가
  일반 suffix로 흐른다. `"op"`이면 현재 suffix와 일치하는 dynamic handle
  boundary까지 선택된 모든 enclosing structured exit를 capture한 뒤
  그 suffix의 raw resumption을 받는 `ability.perform`을 만든다. 후속
  `lower_ability_call`이 `ability.call`을 `effect.dispatch_tail`로,
  `lower_continuation_frames`가 `ability.perform`을 `effect.dispatch_cps`로 낮춘다.
  Operand packing은 이 두 lower 경계에서만 수행한다.
  `op -> Never`에는 suffix를 capture하지 않고 resumption이 없는 `ability.abort`를
  만든다. `lower_continuation_frames`가 기존 필수 ABI operand에 zero-capture reject
  continuation을 공급한다.
  Reject closure의 callable type은 canonical `Resume<R>`이며 다음과 같다.

  ```text
  (Evidence, exact ContinuationFrame<R>, anyref) -> Never
  ```

  세 번째 formal은 읽지 않는다.
  Source operation result는 `Never`로 남는다.
- `tribute_cps.lambda`는 본문을 하나씩 entry 함수로 변환하고 `closure.new`가
  된다. 그 capture는 source 람다가 정한다. 먼저 source 본문들이 convention
  순서로 바깥에서 쓰는 값을 처음 쓰인 순서대로 중복 없이 담고, 그 뒤에 본문의
  `resume`이 소비하는 바깥 arm의 token을 처음 쓰인 순서대로 담는다. Entry 함수는
  바깥 flow의 변환 결과를 직접 참조하지 않고 이 capture만 읽으므로, 람다를 감싼
  본문이 몇 번 변환되든 한 번만 만들어진다. 생성된 continuation의 환경은 변환된
  본문이 바깥에서 쓰는 값을 처음 쓰인 순서대로 담는다.
- `tribute_control.yield value`는 region의 `exit_k(value)`를 호출한다.

일반 structured control은 기존 `scf.*` dialect에 남고
`tribute_control_to_cps`가 region과 suffix를 재귀적으로 변환한다.
`tribute_control.if`는 추가하지 않는다. Region 하나를 고르는 operation(`scf.if`,
`scf.index_switch`)과 case lowering, guarded arm, short-circuit selection의 각
실행 branch는 독립적으로 변환한다. 각 branch의 exit
continuation은 먼저 structured merge에 도달한 뒤 enclosing suffix를 실행한다.
Condition, scrutinee, 앞선 strict value는 source 순서로 한 번만 평가하며 선택된
branch, guard, 오른쪽 항만 실행한다.

`tribute_control.handle`은 delimiter를 만든다:

1. 정상 body yield는 completion region에 정확히 한 번 들어가며 completion
   yield는 enclosing `exit_k`를 계속 실행한다.
2. Operation을 수행한 지점의 row에서 그 label에 묶인 handler가 operation
   argument를 받는다([Row 위치에 따른 evidence 선택](#row-directed-evidence)).
   `fn` arm은 operation result를 yield하고 자동으로 resume한다. `op`으로 선언된
   operation의 `fn` arm은 같은 handle 층을 다시 설치해 계속한다
   ([`handle`](#handle-evidence-extension--handler-closures)).
3. Resumptive general `op` arm은 affine resumption을 받는다.
   `tribute_control.resume`은 수행된 operation result를 공급하고, perform 지점부터
   body 끝까지 capture한 continuation을 그 handle 없이 실행한 뒤, 반환된 body의
   결과로 arm-local suffix를 실행한다. Resumption은 completion을 거치지 않는다.
   Source `op -> Never` arm은 resumption을 받지 않고 바깥 arm의 resumption도
   가리므로, 그 안의 `resume`은 더 안쪽에 중첩된 resumptive arm의 것만 될 수
   있다. 이 arm의 yield type은 enclosing handle result type과 같아야 한다.
   Converter는 rewrite 전에 verifier와 같은 조건을 확인한다.
4. Resume하지 않고 yield하는 general arm은 해당 handle을 직접 완료한다. 포기된
   performed-computation suffix와 completion region을 건너뛴다.
5. Nested handle은 같은 delimiter를 재귀적으로 만든다. Resumed path는 perform과
   body 끝 사이에서 capture된 모든 case/conditional/short-circuit/nested-handle
   frame에 다시 진입한다. Resume은 resume 지점의 suffix를 `ContinuationFrame<M>`
   (`M`은 body의 결과 타입)으로 감싸 resumption에 전달한다. 남은 suffix가 없는
   resume은 [flow의 frame을 그대로](#frame을-그대로-넘기는-자리) 전달한다. 이 frame의 dispatcher는
   resume 지점의 것이므로 재개된 계산이 수행한 operation은 그 handle 층을 거치지 않고
   resume을 호출한 곳의 handler로 간다. Non-resumed path는 해당 frame을 포기한다.

#### Frame을 그대로 넘기는 자리

`Cps` flow에서 operation의 결과가 다른 일을 거치지 않고 flow의 결과가 되면, 그
operation은 suffix frame을 만들지 않고 flow의 frame을 그대로 쓴다. Operation의
결과가 flow의 결과가 된다는 것은 그 결과가 곧바로 flow를 끝내는 `return`이나
`yield`의 값이라는 뜻이며, 꼬리 위치의 structured arm을 끝내는 `scf.yield`를 따라
바깥으로 이어진다. 다음 셋이 이 규칙을 따른다.

- **`tribute_control.handle`:** handle의 exit frame은 flow의 frame이다. Completion과
  resume하지 않는 arm의 `yield`는 flow의 `Done<R>`로 곧바로 간다.
- **`tribute_control.resume`:** resumption에 flow의 frame을 넘긴다. Arm의 flow는 그
  handle의 exit frame을 쓰고, resumption을 운반하는 람다의 flow는 람다가 받은
  frame을 쓴다.
- **Handle body의 `Cps` 호출:** body의 결과가 되는 호출은 body의 frame을 넘긴다.
  Body의 frame은 completion을 `Done`으로 가진 handle 층의 frame이다.

`evidence_plan`을 가진 호출과 `resume`은 이 규칙에서 빠지고 suffix frame을 만든다.
그 선택을 재개 경로에서 다시 적용할 층이 필요하기 때문이다. Source 규칙은
[syntax.md](syntax.md#frame을-남기지-않는-자리)가 정하며, 그 밖의 꼬리 위치 `Cps`
호출은 source `become`일 때만 frame을 넘긴다.

**Frame을 넘기는 body 결과 호출**은 source 규칙이 보장하는 자리의 호출이다. 꼬리
위치에 있는 handle의 body 결과가 되고 `evidence_plan`이 없는 `tribute_control.call`과
`call_indirect`다. Body 결과 자리는 위의 규칙과 같이 body의 `yield`로 곧바로 가는
값이며, 꼬리 위치는 source `become`의 꼬리 위치와 같다
([`tribute_control.tail_call`](../crates/tribute-ir/src/dialect/tribute_control.rs)).
이 호출은 callee의 row가 정한 convention과 관계없이 `Cps`로 들어가 body의 frame을
넘긴다.

- **Named callee:** 본문이 있는 callee의 `Cps` 인스턴스이고, row가 정한 convention이
  `Cps`가 아니면 그 [`Cps` 진입 인스턴스](#cps-진입-본문)다. 본문이 없는 callee는
  row가 정한 인스턴스를 일반 호출하며, 그 호출이 더하는 native 깊이는 한 번이다.
- **Callable value:** 값의 `Cps` convention entry다. 그 entry는 본문이거나
  adapter다.

Class 특수화, 그 검사, 적법화는 이 자리를 같은 판정
(`tribute_cps::passes_body_frame_on`)으로 읽는다. 특수화는 이 판정이 참인 호출에만
`Cps` 진입 인스턴스를 요구하므로, 다른 꼬리 위치 호출과 꼬리 위치가 아닌 handle의
body 결과 호출은 인스턴스를 늘리지 않는다. 그 결과 `become`으로 다시 들어오는 handler
반복(callee의 `Cps` 진입 → callee의 `become` → 감싼 정의의 `Cps` 진입 → 꼬리
handle)은 callee의 convention과 관계없이 native frame을 쌓지 않는다.

Converter는 region, block suffix, `tribute_control.yield`, 검증된
`operation_kind`, callable convention metadata에서 모든 continuation을
도출해야 한다. Typed AST를 다시 scan하거나 AST containment를 검사하거나
operation kind를 추론하거나 case, guard, short-circuit, nested handle 전용 규칙을
추가해서는 안 된다.

`resume`의 위치와 type은 `resume`의 지역 검증이 둘러싼 arm의 type에 대해 검사하고,
affine 규칙(arm의 `resume`끼리 상호 배타적이고, 그 resumption을 운반하는 lambda의
값이 arm 안에서만 쓰이는 것)은 whole-IR verifier가 각 arm의 `resume`과 운반
lambda에서 검사한다. Static 검사는 운반하는 closure의 반복 호출을 막지 못하므로
`lower_continuation_frames`는 `ability.perform`의 raw resumption을 runtime consumed
state로 감싸고 두 번째 호출을 continuation 재진입 전에 거부하거나 trap한다. Resume
token은 이 적법화가 도입하는 값이며 resumptive arm이 받는 마지막 인자로 post-CPS IR에
남는다([`handle`](#handle-evidence-extension--handler-closures)).

Canonical `core.never`인 source `op -> Never`는 resumption과 source suffix
continuation을 만들지 않는다. `ability.abort`를 펼칠 때 기존 ABI에는 capture가 없고
body가 `func.unreachable`인 typed reject continuation을 전달한다.
이 closure는 dispatch가 요구하는 canonical `Resume<R>` type을 정확히 사용한다.
`anyref` formal은 읽지 않는다. Null, in-band sentinel, 임의의 `anyref`는
대체할 수 없으며 호출되면 trap한다.

### 적법화 경계

`tribute-control-pre-cps` named boundary는 검증된 `tribute_control.*`과 일반
value/structured dialect만 허용한다. Frontend 적합성 검사는 `func.*`,
`closure.*`, `func.func_sig`, `closure.closure`, `ability.*`, `effect.*`를 모두 거부한다.
Partial rewrite 도중에는 logical/physical operation이 일시적으로 공존할 수 있지만 이 상태는
named pre-CPS boundary가 아니다.

성공한 shared conversion은 defining rule이
`illegal_dialect("tribute_control")`인 partial
`tribute-control-post-cps` target과 Tribute type walk를 검증한다. 남은
`tribute_control` operation 또는 `func_sig` type은 source
location에서 conversion failure가 된다. 이 경계에는 일관된 physical
`func.*`/`closure.*`/`func.func_sig` graph, [추상 frame 표면](#abstract-continuation-frames),
logical `ability.*` dispatch 표면만 남는다. `lower_continuation_frames`가
추상 frame 표면을 모두 제거한 뒤 `lower_closure_lambda`가 이 shared graph에 남은
모든 `closure.lambda`, 곧 legalization과 `lower_continuation_frames`가 만든 closure의
본문을 추출하지만
`closure.new`, `closure.entry`, `closure.unpack`과 `closure.closure` type은
target ABI validation까지 유지한다. `lower_ability_call`,
`resolve_evidence`, `lower_handle_dispatch`가 `ability.*`를 `effect.*`까지 낮춘 뒤,
target pipeline의 closure storage finalization과 Native/Wasm evidence pass가
backend ABI로 제거한다.
Shared evidence resolution은 lookup/extend용 가짜 함수 정의를 만들지 않는다.
Native extern 선언과 Wasm helper 구현은 각 target evidence pass가 생성한다.
Backend-ready Tribute boundary는 남은 `tribute_control.*`, `ability.*`,
`effect.*`를 각각 독립적으로 거부한다.

논리적 CPS 함수는 source result를 직접 반환하지 않는다. 완료 값은 ContinuationFrame의
`Done<R>`에만 전달되고 logical control result는 `core.never`다. Physical control
lowering은 이를 empty-result 함수와 proper tail transfer로 바꾸며 반환되는
control value를 만들지 않는다. Resume하지 않는 handler arm은 해당 handle의
exit continuation으로 직접 tail transfer하므로 completion region과 포기한 suffix를 구조적으로 건너뛴다.

물리화는 전체 callable과 dispatch/frame/R 계약을 검증하고 변환을 계획한 뒤 적용한다.
실패하면 기존 operation, 타입 참조, attribute와 alias를 변경하지 않는다. Alias,
closure signature, function constant, exact indirect signature, SSA 결과와 block
argument, 중첩 타입 attribute를 함께 변환한다. 일반 `never`·`nil` 치환은 하지 않는다.
`closure.closure` type의 callable은 convention과 무관한
[callable 정체성](#closure-type의-callable)이므로, 물리화는 이를 convention 없이
변환한다. Component type을 변환하고 논리 결과 `[core.never]`는 물리 결과 `[]`로
바꾸며, parameter 속성은 더하지 않는다. Entry 함수, 간접 이전의
exact signature, `Dispatch`의 terminal entry처럼 entry ABI를 가진 것은 자기
convention으로 물리화한다.
Closure tail lowering은 caller·callee·exact indirect signature의 전체 결과 목록을
비교하여 논리 `[never]`와 물리 `[]`를 각각 지원한다.
물리화는 검증에 쓴 provenance 중 이후 단계가 읽지 않는 것을 적용 단계에서 소비한다.
Continuation frame 타입의 `tribute.cps_continuation_frame_result`를 지운다.
물리 frame에서 `R`은 `Done<R>`의 입력 타입이 나타내고, environment는 physical
signature의 순서 있는 입력이다. 값 delimiter 합성은 이렇게 물리화된 frame을 검증하며 frame answer
provenance가 남아 있으면 거부한다. 물리화 이후에 합성되는 함수는 이 속성을 기록하지 않는다.

`tribute.calling_convention`도 operation 종류마다 마지막으로 읽는 단계가 소비하며,
경계 출구에서 일괄로 지우지 않는다. 물리화는 직접 `func.call`/`func.tail_call`과
callee가 closure가 아닌 indirect transfer의 convention을 callee
계약과 대조한 뒤 지운다. Root bridge 합성은 source `main`의 convention을 읽어
wrapper 입력을 만들고, 자신이 만드는 호출에는 이 속성을 기록하지 않는다. Closure
lowering은 closure transfer의 convention과 그것을 감싼 `func.func`의 convention으로
caller·callee 계약을 검증하고 각 함수를 낮춘 뒤 둘 다 지운다. 낮춘 target 호출에는
이 속성을 복사하지 않는다.

[Representation/ABI 경계](abi-boundary.md#representationabi-경계)의 출구 검증은 `Cps`
worker, continuation, `done_k`, handler-dispatch의 result vector가 비어 있고 모든
CPS transfer가 `func.tail_call` 또는 `func.tail_call_indirect`로 끝나는지 검사한다.
이때 의미적 convention은 이미 소비되어 남아 있지 않다. 출구 이후의 backend-ready 검증은 exact signature와
proper-tail operation만으로 같은 성질을 검사한다.
`Step`, trampoline, CPS control-result 역할의 `anyref`와
`__tribute_cps_control` private enum은 거부한다. Boxed source value와 erased effect
payload에 쓰는 일반 `anyref`는 이 검사의 대상이 아니다. Closure와 dispatch closure
field는 `anyref`가 아니라 closure base 타입을 쓴다.

<!-- markdownlint-disable-next-line MD033 -->
<a id="abstract-continuation-frames"></a>

### 추상 frame 표면

CPS legalization은 continuation의 **모양**만 정한다. 어느 suffix가 closure가 되는지,
completion과 handler arm이 어떤 closure인지, 각 transfer가 어떤 evidence 선택을
갖는지가 여기에 속한다. Frame이 operation을 바깥 handle로 전달하고 재개될 때 자기
층을 다시 만드는 runtime 장치는 정하지 않는다. 그 사이의 계약이 `ability` dialect의
추상 frame 표면이며, operation과 verifier 계약은
[tribute-dialects.md](tribute-dialects.md#ability-continuation-frame-표면)를
따른다.

| 표면 | 뜻 |
| --- | --- |
| `ability.frame<R>` | 답 타입이 `R`인 불투명한 `ContinuationFrame<R>` |
| `ability.suffix_frame` | suffix completion으로 들어가는 frame. 바깥 frame을 감싼다 |
| `ability.selected_frame` | 선택을 가진 transfer가 받은 frame 대신 넘기는 [selection 층](#selection-층)의 frame |
| `ability.exit` | frame의 `Done<R>`로 값을 이전한다 |
| `ability.handle` | handle 층을 설치하고 body에 그 층의 frame을 준다 |
| `ability.perform`, `ability.abort` | frame의 dispatcher로 operation을 보낸다 |
| `ability.delimit` | CPS region을 끝까지 실행하고 그 답을 값으로 낸다 |

CPS legalization은 이 표면으로 다음을 표현한다.

- CPS 직접·간접 호출, `resume`, 구조적 분기의 suffix는 `ability.suffix_frame`으로
  감싼 frame을 받는다. 호출과 `resume`의 evidence 선택은 transfer와 그 frame에 같은
  `evidence_plan`으로 싣는다. 구조적 분기의 frame에는 선택이 없다.
- `Cps` callable, completion, 생성된 continuation은 `ability.frame<R>`를 받고, 값을
  내보낼 때 `ability.exit`를 쓴다.
- `tribute_control.handle`은 handle 뒤 suffix의 frame을 exit frame으로 하는
  `ability.handle`이 된다. Completion과 handler arm closure, arm 표는 operand와
  속성으로 넘긴다. `resume`이 가진 evidence 선택도 CPS legalization이 `resume`
  transfer에 그대로 싣는다.
- General `op`은 현재 frame과 raw resumption을 받는 `ability.perform`이 된다.
- `Cps`가 아닌 flow 안의 `handle`, `resume`, `Cps` 호출은
  [값 delimiter](#값-delimiter)인 `ability.delimit`의 region 안에 둔다.

`lower_continuation_frames`는 `tribute_control_to_cps` 바로 뒤에서 이 표면을 모두
펼친다. 각 operation은 자기 operand와 속성만으로 펼치며 다른 frame이나 source IR을
다시 보지 않는다.

- `ability.frame<R>`는 `Done<R>`, `Dispatch<R>`, 그리고 [selection 층](#selection-층)의
  기록 `Selected<R>`의 nullable box를 담은 nominal `ContinuationFrame<R>` layout이
  된다. Signature, closure type, block argument, 타입 속성을 함께 바꾼다. Layout
  이름은 module을 걷는 순서로 정하며 의미를 갖지 않는다. Selection 층이 아닌 frame은
  셋째 필드가 null이다.
- `ability.selected_frame`은 [selection 층](#selection-층)의 frame이 된다. Frame
  타입마다 그 층의 dispatcher를 만드는 factory 하나를 둔다.
- `ability.suffix_frame`은 [재개된 frame](#row-directed-evidence) 규칙의 suffix 층이다.
  `Done`은 frame을 만든 evidence와 바깥 frame으로 suffix를 실행한다. `Dispatch`는
  operation을 바깥 frame의 dispatcher로 넘기고, 재개되면 재개 시점의 evidence와
  frame으로 이 층을 다시 만든 뒤 안쪽 계산에 선택을 적용한 evidence를 넘긴다.
- `ability.handle`은 [dispatch 계층](#dispatch-layers)과
  [`handle`](#handle-evidence-extension--handler-closures) 절의 장치를 만든다. Fresh
  prompt, `fn` operation의 `fn` arm을 담는 marker dispatcher, 층의 dispatcher와 그
  factory, 처리하지 않은
  operation의 재개가 층을 다시 설치하는 resume factory, exact resume token,
  `ability.handle_dispatch`가 여기서 생긴다.
- `ability.perform`은 raw resumption을 one-shot 상태로 감싸 erased `Resume<R>`로 만든 뒤
  frame의 `Dispatch<R>`와 함께 [`effect.dispatch_cps`](#op-operation-continuation-dispatch)로
  낮춘다. `ability.abort`는 reject continuation을 쓴다.
- `ability.exit`는 frame의 `Done<R>`로 proper tail transfer한다.
- `ability.delimit`은 `effect.delimit`이 된다. Body closure가 받는 frame의 타입이
  layout으로 바뀔 뿐 delimiter의 장치는 여기서 만들지 않는다.

이 pass 뒤에는 `ability.frame` 타입과 추상 frame operation이 남지 않는다. 남는
`ability.*`는 `ability.call`과 `ability.handle_dispatch`뿐이다. Target이 delimited
control을 다른 runtime 장치로 구현한다면 이 pass 대신 자기 lowering으로 같은 표면을
소비할 수 있다.

## 핵심 설계

### `fn` operation: direct dispatch

직접형 입력은 위 규칙의 `operation_kind = "fn"` perform이며,
`tribute_control_to_cps`는 continuation을 만들지 않고 기존 `ability.call`
경로로 내린다:

```text
%result = ability.call @Logger @log(%arg) : (ArgType) -> ResultType
```

`lower_ability_call`은 enclosing callable의 exact `EvidenceDirect`/`Cps`
convention과 `CallableAbi`가 정한 첫 evidence parameter를 확인한다. Evidence와
같은 타입인 다른 parameter를 찾거나 본문에서 hidden input을 추론하지 않는다.
Convention이 없거나 slot/type이 잘못되면 lower하지 않고 ability boundary에서
거부한다. Source argument를 canonical payload로 pack한 뒤 이 evidence를 명시적으로
받는 `effect.dispatch_tail`을 만든다. Backend는 marker에서 `tr_dispatch_fn`을
선택해 일반 indirect call을 수행한다. 반환된 값은 erased source result다.

### `op` operation: continuation dispatch

`lower_continuation_frames`는 `ability.perform`의 frame 타입 `ability.frame<R>`에서
답 타입 `R`을 구하고, frame의 `Dispatch<R>`와 one-shot으로 감싼 resume을 꺼낸 뒤
payload를 pack한다.

```text
%product = pack %args into the canonical operation payload product
%payload = cast %product to anyref
effect.dispatch_cps @State @get(%payload) [%ev, %dispatch, %resume] -> R
```

`->` 뒤에 쓰는 필수 `answer_type: Type`은 `ContinuationFrame<R>`의 의미적 `R`이다. 호출 결과,
물리화 완료 marker 또는 callable provenance가 아니며 `ability.perform`에 중복하지
않는다. Dispatch가 요구하는 resume과 실제 resume의 exact 타입이 같아야 한다.
같은 `R`을 가진 서로 다른 nominal frame도 호환되지 않는다. Dispatch와 resume의
convention은 `Cps`이고 environment 위치는 둘 다 1이다. 이미 낮춘 closure는
기존에 인증된 callable provenance만 사용하며 이름이나 저장 형태에서 추론하지 않는다.
누락되거나 잘못된 attribute 및 frame·R 불일치는 명시적 lowering 오류다.

<!-- markdownlint-disable-next-line MD033 -->
<a id="dispatch-layers"></a>

### Dispatch 계층

여기에는 서로 다른 세 dispatch 계층이 있다.

1. `ContinuationFrame<R>`의 내부 `Dispatch<R>`는 handle 층의 dispatcher다. Resume에서
   다시 만드는 CPS closure이며 `(evidence, resume, prompt, ability_id, op_id,
   payload)`를 받는다.
2. `effect.dispatch_cps(evidence, dispatch, resume, payload)`는 필수
   `answer_type = R`을 보존하는 결과 없는 대상 독립적 operation이다.
3. 대상 dispatch ABI는 compiler-owned
   `(Evidence, Environment, Resume, Prompt, AbilityId, OperationIndex, Payload)`
   입력과 빈 결과 목록을 갖는다.
   Native는 canonical shared signature에 기존 Native 변환을 적용하여
   `(ptr, ptr, ptr, i32, i32, i32, ptr) -> ()`를 얻는다. Wasm은 대상의 canonical
   evidence 저장 타입, closure base 타입, 세 i32와 payload 타입을 사용한다.
   Environment는 dispatch closure 자신이므로 Environment와 Resume 입력은 모두
   closure base이며 일반 `wasm.structref`로 대체하지 않는다. 기존 대상 타입 변환은
   정확한 공통 closure 저장 타입을 이 base로 변환한다.

Evidence 배열 참조와 두 closure 입력은 canonical 타입 동일성을 그대로 요구한다.
다른 배열 표기는 evidence 배열이 아니며, 일반 `wasm.structref`는 공통 closure
layout이 아니다. Payload 슬롯만 [물리적 참조 할당 가능성](wasm-backend.md)을
받아들인다. Payload packing의 `anyref` upcast가 no-op이면 concrete 참조가 남으므로,
등록된 struct·array 참조, `heap.box` 표기, 소거된 ADT 표기가 `anyref` 슬롯을
만족한다. 고정 ABI의 입력 개수와 순서, 그리고 `answer_type`에서 독립적으로
구성되는 signature는 이 완화와 무관하게 유지한다.

의미 계약은 closure 타입 소거와 physicalization 변경 전에 검증한다. 최종 target
lowering은 실제 operand와 독립적으로 고정 signature를 구성하고 operand를 대조한다.
서로 다른 유효한 `R`도 동일한 물리 ABI를 가지며 resume의 frame은 별도 dispatch
입력이 아니다. `answer_type`은 일반 재귀 타입 변환에 참여하고 effect operation 제거
시 소비한다. Raw target call에 복제하지 않으며 결과를 반환하는 별도 dispatch
호환 경로를 두지 않는다.

정의, lambda, adapter, direct/indirect call, return, suffix, resume, handle은
ContinuationFrame을 같은 callable provenance로 전달한다. 내부 Dispatch를 effect operation이나
target handler ABI로 대체하지 않는다.

Effect point 이후의 코드는 이미 `%continuation` closure 안에 있으므로,
`ability.perform` 이후의 같은 function-body ops는 dead code가 된다.

이 lowering은 source kind를 재분류하지 않는다. 일반 `op` handler가 실제로
항상 tail-resumptive인지 분석하여 tail path로 최적화하는 작업은 표준 `"op"`
semantic lowering 이후의 별도 IR optimization이다.

### 값 delimiter

`Cps`가 아닌 callable은 `Done<R>`로 이전할 frame이 없다. 그 안에서 CPS 제어가 필요한
계산은 **값 delimiter**가 감싼다. Delimiter는 CPS region을 끝까지 실행하고 그 답을
일반 값으로 낸다.

**대상.** `Direct` 또는 `EvidenceDirect` flow에서 다음 셋이 delimiter의 region이 된다.

- `handle` 식
- `resume`
- `Cps` callable의 호출. Class 없는 tail 때문에 `Cps`인 정의를 닫힌 row로 호출할 때
  생긴다

**성립 조건.** Region 전체가 바깥에 요구하는 row, 곧 안의 handle이 처리하고 남은
row는 그것을 둘러싼 callable의 row에 포함된다. 그 callable이 `Cps`가 아니므로 이
row에는 `op`를 가진 ability도, class가 없는 tail도 없다. 따라서 region 안에서 수행한
`op`는 모두 region 안의 handle이 처리하고, 계산은 반드시 delimiter의 `Done<R>`에
도달한다. 재개하지 않는 arm의 이전 대상도 region 안에 있는 handle의 exit다.

**Delimiter를 벗어난 resumption.** Arm이 받은 resume token은 handle의 답에 담겨
delimiter 밖으로 나갈 수 있다. 재개된 계산은 재개한 지점이 준 frame에서 끝난다
([재개된 frame](#row-directed-evidence)). 이미 끝난 delimiter의 frame으로 돌아가지
않는다. Terminal `Done<R>`는 두 번째 쓰기에서 trap한다.

**구성.** Delimiter는 다음을 소유한다.

- 답을 담는 completion cell. [`heap.cell`](tribute-dialects.md#heapcell)이다. 답은
  region이 끝나야 생기므로 cell은 답 없이 만들어진다. Cell의 값은 완료 표시
  `core.i1`과 답 slot을 필드로 가진 compiler 소유 struct이며, cell 안에 inline으로
  놓인다. 답 slot은 `R`이 `core.nil`이면 `core.nil`이고, 그 밖에는 `R`을 지운
  `tribute_rt.anyref`다. Cell은 완료 표시 `false`와 빈 slot(nil 또는 null)으로 시작한다.
  `Done<R>`는 완료 표시를 읽어 이미 `true`이면 trap하고, 아니면 완료 표시를 `true`로,
  slot을 지운 답으로 함께 쓴다. 완료 표시가 slot과 따로 있으므로 `core.nil` 답의 두 번째
  쓰기도 구별한다. Delimiter는 region이 끝난 뒤 slot을 읽어 `R`로 되돌린다.
- cell에 정확히 한 번 쓰는 terminal `Done<R>`
- 도달할 수 없는 terminal `Dispatch<R>`. 도달하면 trap한다
- 이 둘을 담은 exact `ContinuationFrame<R>`

Region은 `(Evidence, ContinuationFrame<R>) -> core.never`인 `Cps` closure이며
evidence와 이 frame을 받는다. Region을 별도의 `Cps` callable로 두므로 그 안의 proper
tail transfer는 다른 `Cps` callable과 같은 검증을 받는다. Evidence는
`EvidenceDirect` flow에서는 그 flow의 evidence다. `Direct` flow는 evidence를 받지
않으므로 delimiter가 `effect.initial_evidence`로 초기 evidence를 만들어 넘긴다. 그
flow의 row가 비어 있어 바깥 handler를 볼 일이 없다. Region의 proper tail chain이
끝나면 delimiter는 cell을 읽어 `R` 값을 낸다.

**단계별 책임.** `tribute_control_to_cps`가 `ability.delimit`을 만들고 region을
CPS로 legalize한다. Frame 펼치기는 region의 frame 타입에 layout을 주고 operation을
`effect.delimit`으로 낮춘다. CPS signature 물리화 뒤의 target ABI 경계가 cell,
frame 생성, 결과 없는 ordinary call, cell 읽기를 합성하고,
`effect.initial_evidence`를 target의 초기 evidence로 바꾼다. Frame contract는
명시적 result/layout provenance로 검사하며
closure 이름, arity 또는 erased storage에서 추론하지 않는다. 이 adapter는
answer-type polymorphism, trampoline, in-band sentinel 또는 control carrier가 아니다.

**검증.** Post-CPS 검증은 `Cps`가 아닌 flow에 delimiter 밖의 CPS transfer가 있으면
거부한다. Delimiter의 region이 요구하는 row에 `op` ability나 class 없는 tail이 있어도
거부한다.

**비용.** Delimiter를 지날 때마다 cell과 frame을 만들고, region은 native 호출
하나의 깊이를 쓴다.

### Root `main`

Root `main`의 convention도 그 row에서 정해진다. Root `main`에 남을 수 있는 residual
effect는 source 계약이 정하며, 그 밖의 residual general effect는 backend 전에
거부한다. Nested module의 `main`은 일반 worker다.

Root bridge 합성은 source `main`을 root worker로 바꾸고, hidden 매개변수가 없는
Direct wrapper `main`을 합성한다
([진입점 계약](abi-boundary.md#representationabi-경계)). Wrapper는 worker 규약이 요구하는
입력을 스스로 만든다.

| Worker 규약 | Wrapper가 만드는 입력 | Wrapper의 결과 |
| --- | --- | --- |
| `Direct` | 없음 | worker 결과 |
| `EvidenceDirect` | target의 초기 evidence | worker 결과 |
| `Cps` | [값 delimiter](#값-delimiter)의 evidence와 frame | delimiter의 값 |

Root 계약이 허용한 general effect는 wrapper가 delimiter 안에 설치한 handle이
처리한다. 그 handle 뒤에 남는 row가 delimiter의 성립 조건을 만족해야 한다.

그래서 root마다 worker는 정확히 하나이고, wrapper는 export 규약을 보존하지 않는다.
Native entrypoint와 Wasm `_start`는 source calling convention을 읽지 않는다.

### `handle`: evidence extension + handler closures

`lower_continuation_frames`는 `ability.handle`을 펼쳐 두 종류의 dispatch closure를
만든다. Environment를 포함한 물리적 입력은 다음과 같다:

- Handle 층의 dispatcher: `(Evidence, Environment, Resume, Prompt, AbilityId,
  OperationIndex, Payload) -> ()`. General `op` handler용이며 body의
  `ContinuationFrame`이 [내부 `Dispatch<R>`](#dispatch-layers)로 운반한다. Prompt가
  자기 handle의 것이면 arm으로, 아니면 바깥 dispatcher로 indirect tail transfer한다.
  `op`으로 선언된 operation을 처리하는 `fn` arm도 이 dispatcher가 맡는다.
- `tr_dispatch_fn`: `(Evidence, Environment, OperationIndex, Payload) -> anyref`.
  `fn`으로 선언된 operation의 `fn` arm용이며 marker에 저장된다. `anyref`는 erased
  source result다.

`op`으로 선언된 operation의 perform은 arm의 종류와 관계없이 frame의 dispatcher로 가며
marker의 `tr_dispatch_fn`을 거치지 않는다. 결과가 `Never`가 아니면 raw resumption을
capture해 보내고, `op -> Never`는 resumption 없이 `ability.abort`로 보낸다.
General operation은 marker에서 prompt만 읽고 dispatch는 frame이 담은 handle 층의
dispatcher가 맡는다. 이 dispatcher들은 source에서 handle 식이 중첩된 순서를 따라
안쪽에서 바깥쪽으로 이어지는 사슬을 이룬다. 어느 handle 식의 dispatcher인지는
정적으로 정해지지만, dispatcher 값은 층과 함께 다시 만들어진다. 그래서 body 안의
operation과 suffix는 dispatcher를 capture하지 않고 받은 frame에서 읽는다. Marker는
general operation의 dispatch closure를 담지 않는다.

Handle 하나는 실행 중 여러 번 설치될 수 있다. 처음 설치한 것과 재개된 계산이 다시
만든 것([재개된 frame](#row-directed-evidence))을 각각 그 handle의 **층**이라 한다.
층마다 handle이 빠져나갈 `ContinuationFrame`과 바깥 evidence가 다르므로, arm은 이
둘을 capture하지 않고 자신을 부른 층에게서 받는다.

- General arm: `(Evidence, ContinuationFrame<R>, operation argument...,
  resume token)`. Evidence와 frame은 층의 바깥 evidence와 handle의 exit frame이다.
  Resumptive arm만 token 하나를 받으며, token은 legalization이 도입한 값이다.
  Token은 `ResumeExact<I, M>`, 곧 `(Evidence, ContinuationFrame<M>, I)`를 받는
  exact `Cps` closure이며 `I`는 operation result 타입, `M`은 body의 결과 타입이다.
  Token은 body에서 capture한 raw resumption으로 completion과 handle 층 없이 곧바로
  전달한다. Arm 본문의 `resume`과 resumption을 운반하는 lambda 본문의 `resume`이 같은
  token을 쓰며, 그 lambda의 closure는 token을 담는다.
- `fn` arm: `(Evidence, operation argument...)`. `fn` operation의 arm이면 층의
  `tr_dispatch_fn`이 그 층의 바깥 evidence를 capture해 넘기며, operation을 수행한
  지점의 evidence는 쓰지 않는다. `op` operation의 arm이면 층의 dispatcher가 같은
  guard 아래에서 층의 바깥 evidence로 arm을 EvidenceDirect로 부른 뒤, 그 층을 다시
  설치하는 resumption(외부 dispatch가 쓰는 층의 resume factory와 같다)을 바깥
  evidence, exit frame, arm의 값으로 부른다. Marker의 `tr_dispatch_fn`은 `fn`
  operation의 `fn` arm만 담는다.

`resolve_evidence`는 explicit handler delimiter의 prompt와 dispatch closure를
소비하여 `effect.extend`를 만든다. Fresh prompt placeholder는 해당 delimiter에서
한 번만 materialize하며, body의 evidence 인자 사용을 확장된 값으로 치환한다.
호출이 가진 evidence 선택(`evidence_plan`,
[tribute-dialects.md](tribute-dialects.md#direct-style-control))은
같은 pass가 그 호출의 evidence operand 앞에 `effect.mask`/`effect.dup`과
`effect.tail`/`effect.push`/`effect.with_tail`로 만들고 속성을
지운다. `fresh`는 `effect.initial_evidence`가 된다. Delimiter의 선택은 extend 전에
바깥 evidence에 적용한다.
CPS legalization은 선택을 계산하거나 바꾸지 않고 만든 호출로 옮기기만 한다. 층을
다시 만드는 transfer와 delimiter에도 같은 선택을 옮긴다.
이 pass는 함수 signature나 본문 형상에서 hidden evidence를 추론하지 않는다.

```text
%ev2 = effect.extend @State %ev, %prompt_tag, %tr_dispatch_fn, %outer : !Evidence
```

Marker와 Evidence는
[compiler 소유 runtime 모듈](modules.md#compiler-소유-runtime-모듈)
`std::runtime::evidence`에 선언한 source 타입이며 두 target이 같은 선언을 쓴다.

```rust
pub(pkg) struct Marker {
    ability_id: Int,
    prompt_tag: Nat,
    tr_dispatch_fn: Option(Dispatch),
    shadowed: Option(Marker),
    outer: Slots(Marker),
}
```

Evidence는 [`Slots(Marker)`](types.md#slots)다. 아래에서 `Evidence`는
`Slots(Marker)`를 줄여 쓴 것이다. 필드의 뜻은 다음과 같다.

- `ability_id`: 정렬된 evidence를 찾는 key
- `prompt_tag`: 그 handler를 설치할 때 만든 prompt
- `tr_dispatch_fn`: tail-resumptive `fn` handler의 dispatch closure. 없으면 `None`
- `shadowed`: 이 marker가 가린 같은 ability의 marker. 없으면 `None`
- `outer`: 그 handler를 설치한 지점의 evidence

`Dispatch`는 runtime 모듈 전용 compiler 소유 타입이며 IR에서
[closure base](tribute-dialects.md#closure-저장-layout) 타입이다. 위의
`tr_dispatch_fn` signature를 가진 closure를 담는다. Runtime code는 이 값을
저장하고 돌려주기만 하며 부르지 않는다.

Evidence는 ability id 기준으로 정렬된 marker 배열이다. 각 칸은 그 ability의 가장
위 marker이며, marker는 자신이 가린 같은 ability의 marker를 `shadowed`로 가리킨다.
Marker의 `outer`는 그 handler를 설치한 지점의 evidence, 즉 설치의 선택을 적용하기
전의 바깥 evidence다. Handler 설치, `mask`, `dup`은 모두 새 evidence 값을 만들며
기존 값을 바꾸지 않는다.

Row가 여러 tail의 합집합인 callable이 받는 tail별 evidence도 같은 배열의 칸에
담는다. `i`번째 tail의 칸은 key가 `ability::tail_slot_id(i)`인 marker이고, 그
`outer`가 tail의 evidence다. 이 key는 음수이며 ability id는 음수가 아니므로 서로
겹치지 않는다. Handler 설치, `mask`, `dup`은 다른 칸을 그대로 복사하므로 tail 칸은
그 evidence에서 파생된 값에 그대로 남는다. Tail 칸이 없는 evidence에는 추가 비용이
없다.

Marker의 source 선언이 필드 순서와 타입의 유일한 정의다. Marker는 runtime 항목
`std::runtime::evidence::Marker`이며 root module의 `tribute.types` 속성에서 이
경로의 항목이 그 IR 타입을 게시한다.
Hidden evidence parameter나 frame field처럼 evidence 타입이 필요한 shared pass는
root module의 `tribute.types`에서 marker 타입을 읽고, 그 marker를 원소로 하는
`adt.array`를 evidence 타입으로 쓴다. Layout 변환이 module 속성의 타입도 변환하므로
게시된 marker는 변환된 layout을 따라간다. Module을 볼 수 없는 operation schema는
evidence를 nominal struct 값의 `adt.array`라는 모양으로만 확인하고, 정확한 marker는
module을 가진 pass가 확인한다. Marker를 만들고 필드를 읽는
code는 runtime 모듈 안에만 있으며, effect lowering과 그 밖의 pass는 marker를 직접
만들거나 읽지 않는다.

빈 evidence는 evidence 타입의 원소 없는 `adt.array_of`다. Root 진입 bridge가 이것으로
처음 evidence를 만든다.
<!-- markdownlint-disable-next-line MD033 -->
<a id="evidence-lookup"></a>
같은 `ability_id`의 handler를 다시 설치하면 새 marker가 기존 marker를 가린다
(shadow). Lookup은 가장 위의 marker를 고르고, 가려진 marker는 아래에 남는다.
호출의 evidence 선택이 이 순서를 row 구조에 맞추므로, 가장 위의 marker는 항상
현재 callable row의 명시 label에 묶인 handler다.

#### Prompt와 handler 인스턴스

중첩된 handler에서 올바른 경계를 찾기 위해 prompt가 필요하다:

```text
스택 (아래가 바닥)
─────────────────────
[State prompt: P1]     ← 바깥쪽 run_state
[Logger prompt: P2]    ← run_logger
[State prompt: P3]     ← 안쪽 run_state (같은 ability 중첩)
[현재 실행 지점]        ← State::get() 호출
─────────────────────
```

`State::get()`은 evidence에서 State의 가장 위 marker를 조회한다. 그 marker는 호출
지점의 row가 명시한 State에 묶인 handler의 것이다. Shared CPS
conversion이 만든 suffix continuation과 frame이 담은 handle 층의 dispatcher는 그 marker의
prompt(P3)를 기준으로 handler boundary와 resume 경로를 연결한다. 이 그림은
논리적 delimiter 중첩이며 machine stack을 runtime에 탐색한다는 뜻이 아니다.

Evidence 기반 dispatch에서 두 식별자가 협력한다:

| 식별자 | 역할 | 결정 시점 | 범위 |
| ------ | ---- | --------- | ---- |
| `ability_id` | 어떤 ability인지 식별 | 컴파일 타임 | 프로그램 전역 |
| `prompt_tag` | 어떤 handler 인스턴스인지 식별 | 런타임 | 동적으로 생성 |

둘은 N:N 관계다. 같은 ability를 중첩하면 `ability_id`는 같고 `prompt_tag`는
다르다. 한 handle이 여러 ability를 처리하면 `ability_id`는 다르고, 그 handle의 모든
ability marker가 같은 `prompt_tag`를 공유한다.

```rust
fn inner(comp: fn() ->{e, State(Int)} Int) ->{e} Int {
    handle comp() {                      // prompt_tag = P2
        op State::get() { become inner(fn() resume 10) }
        op State::set(v) { become inner(fn() resume Nil) }
    }
}

fn nested_state_example() -> Int {
    handle inner(fn() State::get()) {    // prompt_tag = P1
        op State::get() { 20 }
        op State::set(v) { 0 }
    }
}
```

`comp` 안의 `State::get()`은 다음 순서로 처리된다.

1. Evidence에서 `ability_id`로 marker를 조회한다. 그 instance의 가장 위 marker,
   곧 안쪽 handle(P2)의 marker가 선택된다.
2. Marker의 `prompt_tag`(P2)와 ability/operation identity를 frame의 dispatcher에
   전달한다.
3. Dispatcher가 이미 생성된 suffix continuation과 안쪽 handler를 연결한다.

#### Runtime identity와 ordering

`ability::compute_ability_id`는 ability instance를 선언하는 `ability.decl`의
symbol, 곧 instance key의 hash로 31-bit runtime key를 만든다. Operation index는 그
symbol과 operation 이름의 hash다. 둘 다 참조만으로 계산하며 선언을 읽지 않는다.
Marker의 `i32` slot에 음수가 아닌 값으로 저장하고, 음수 key는 위의 tail 칸이 쓴다.
Call-site와 handler 설치가 같은 함수를 사용한다. Type parameter가 다른
ability instance는 별도 key를 가진다.

Instance key는 frontend가 typecheck된 source type argument에서 만들어
`ability.decl`의 `sym_name`으로 쓴다. Lowering된 표현
타입에서 만들지 않는다. 표현이 같은 source 타입(`Int`와 `Nat`)이나 모양이 같은
서로 다른 nominal 타입도 별도 instance다. Instance의 타입 인자는 IR에 나타나지
않으므로 이후 단계의 타입 변환은 runtime key를 바꿀 수 없다. Runtime array는 이
key로 정렬하고 binary search로 그 instance의 marker 칸을 찾는다. 표준 ability와
사용자 ability에 별도 연속 번호 대역을 예약하지 않는다.

<!-- markdownlint-disable-next-line MD033 -->
<a id="row-directed-evidence"></a>

#### Row 위치에 따른 evidence 선택

[type-inference.md](type-inference.md#호출의-evidence-선택)가 각 호출에 정하는 선택은
caller evidence의 ability별 marker 순서에 대한 두 연산으로 표현된다.

| 연산 | 뜻 | 쓰는 경우 (`k`) |
| --- | --- | --- |
| `mask L` | `L`의 가장 위 marker를 걷어 내 그 아래 marker를 드러낸다 | 0 |
| (없음) | 그대로 전달한다 | 1 |
| `dup L` | `L`의 가장 위 marker를 한 번 더 쌓는다 | 2 |

Row가 여러 tail의 합집합인 callable에 관한 선택은 세 연산을 더 쓴다.

| 연산 | 뜻 | 쓰는 경우 |
| --- | --- | --- |
| `tails [plan, ...]` | Caller evidence에 각 tail의 선택을 적용한 값을 callee evidence의 tail 칸에 넣는다 | 이런 callee의 호출 |
| `select i` | Evidence를 `i`번째 tail 칸이 담은 evidence로 바꾼다 | Callee row의 tail이 자기 `i`번째 tail인 호출 |
| `push L` | 고른 evidence 위에 원래 evidence의 `L`의 가장 위 marker를 얹는다 | `select`나 `fresh` 뒤, callee가 caller의 명시 `L`을 받는 자리 |
| `fresh` | Evidence를 빈 evidence로 바꾼다 | 닫힌 row가 받는 evidence. 뒤따르는 `push`가 그 row의 label을 얹는다 |

`tails`의 각 선택과 `push`는 그 호출이 시작한 evidence에서 읽는다. Tail의 evidence는
그 자체로 완전한 evidence다. 인스턴스 row가 caller의 tail로 이어지는 tail의
evidence는 caller가 받은 tail 칸을 그대로 가지고, 닫힌 row의 evidence는 `fresh`로
만들어 그 row의 label만 가진다. Callee가 받는 tail 칸은 caller가 받은 같은 번호의
칸을 대신한다. 대신한 칸을 다시 읽는 연산은 없으므로 그 칸은 남기지 않는다.

이런 callable은 언제나 자기 tail 칸을 가진 evidence로 실행된다. 직접 호출은 `tails`로
칸을 채우거나, 모든 tail이 caller의 같은 번호 tail이면 caller의 칸을 넘긴다. 값으로
쓰인 이런 callable은 참조마다 진입 lambda가 된다. 그 lambda는 값의 row를 가지고
본문에서 그 function을 `tails`를 가진 일반 호출로 부른다
([type-inference.md](type-inference.md#여러-tail의-합집합인-row)). 그래서 `select`는
callee가 그 사이에 설치한 handler를 보지 않는다. 진입 lambda의 호출은 `tails`를
기억해야 하므로 frame을 남긴다. 값의 row가 열려 있고 그 값을 명시 instance가 더 많은
row로 넘기면, 진입 lambda는 더해진 instance의 handler를 자기 선택과 각 tail의 선택에서
먼저 `mask`한다. 그 handler는 값의 row tail과 그 tail의 handler 사이에 있기 때문이다.
Handler marker가 없는 ambient `Io`는 가리지 않는다.

선택이 모두 그대로 전달인 호출은 evidence를 바꾸지 않는다. 선택은 직접 호출,
간접 호출, closure 호출, `resume`에 똑같이 적용한다. Perform은 별도의 분류 없이
가장 위의 marker를 사용한다. Typechecking이 perform의 label을 언제나 둘러싼
callable 또는 handle body row의 명시 label로 확정하기 때문이다.

Handler와 evidence의 연결은 다음과 같다.

- **Handle body:** 처리하는 label마다 `effect.extend`로 새 marker를 쌓은 evidence를 받는다.
  바깥 row가 명시한 label이 처리하는 label이거나 body row가 명시하지 않은 label이면
  extend 전에 `mask`로 그 바깥 marker를 걷어 낸다
  ([type-inference.md](type-inference.md#호출의-evidence-선택)).
- **Handler arm, `do` arm:** handle을 설치한 층의 바깥 evidence로 실행한다.
  General arm은 handle 층의 dispatcher에게서 이 evidence와 exit frame을 받고,
  `fn` operation의 `fn` arm은 층의 `tr_dispatch_fn`이 capture한 evidence를 받는다.
  `op` operation의 `fn` arm은 층의 dispatcher에게서 이 evidence를 받는다. Perform
  지점 evidence는 arm에 전달하지 않는다. 언어는 `fn` arm 본문이 `op`를 선언한
  ability에 닿지 않음을 보증하므로([abilities.md](abilities.md#fn-operation-handler)),
  `fn` arm은 non-CPS callable이다. `tr_dispatch_fn`은 non-CPS callable이고 `fn`
  operation의 perform 지점은 continuation frame을 만들지 않는다.
- **Arm 안의 `resume`:** [abilities.md](abilities.md#resume이-재개하는-계산)에 따라
  `resume`이 놓인 위치와 관계없이 그 지점의 evidence를 continuation에 넘긴다. Arm
  본문의 resume은 arm evidence를, arm 안 lambda의 resume은 그 lambda가 받은
  evidence를, arm에 중첩된 handle body 안의 resume은 그 body의 evidence를 넘긴다.
  Resume이 가진 `evidence_plan`을 그 evidence에 적용한다. 재개된 계산에는 그 handle의
  marker가 없으므로, 그 handle이 처리하던 label도 넘긴 evidence의 marker에 묶인다.
- **재개된 frame:** 포착된 경로의 각 frame은 resume이 넘긴 evidence에서
  자기 위치까지의 호출 선택과 그 사이에 설치된 handler(설치의 `mask` 포함)를 다시
  적용한 evidence를 본다. 포착 시점의 evidence를 그대로 재사용하지 않으며,
  resume이 넘긴 evidence를 모든 frame에 그대로 흘리지도 않는다.

재개는 포착된 경로의 층을 바깥에서 안쪽으로 다시 만든다. 각 층은 들어온 evidence로
자기 suffix나 completion의 `Done`을 만들고, 아래 표대로 바꾼 evidence를 안쪽 층에
넘긴다.

| 층 | 안쪽에 넘기는 evidence |
| --- | --- |
| CPS 직접·간접 호출의 suffix | 그 호출의 선택을 적용한 것. `tails`, `select`, `push`도 들어온 evidence에서 다시 계산한다 |
| `resume`의 suffix | 그 resume의 선택을 적용한 것 |
| 구조적 분기의 suffix | 그대로 |
| 설치된 handle | 설치의 선택(`mask`)을 적용하고 같은 prompt로 다시 extend한 것 |
| [Selection 층](#selection-층) | 그 층의 selection을 들어온 evidence로 instantiate한 것 |

설치된 handle의 층은 그 handle이 처리하지 않은 operation이 바깥 handler로 나갔다가
재개될 때 다시 만들어진다. 재개된 계산이 그 handle 안에 있기 때문이다. 새 층의 arm과
`do` arm은 층에 들어온 evidence와 그 층의 exit frame으로 실행된다. 그 handle 자신이
처리한 operation의 `resume`은 층을 다시 만들지 않는다. 재개된 계산에는 그 handle이
없다.

`EvidenceDirect` 호출은 frame을 만들지 않으므로 선택을 호출 지점에서만 적용한다.

두 target의 effect lowering은 `std::runtime::evidence`의 같은 runtime 항목 함수를
그 canonical 경로(`std::runtime::evidence::extend` 등)로 찾아 부른다. Lowering은
`effect.extend`의 dispatch closure를 `Option(Dispatch)`의 `Some`으로 감싸 넘긴다.
`None`인 `tr_dispatch_fn`은 runtime 항목 안에서만 만들어진다(`with_tail`의 tail 칸).

```rust
fn lookup(ev: Evidence, ability_id: Int) ->{} Nat
fn lookup_tr(ev: Evidence, ability_id: Int) ->{} Dispatch
fn extend(
    ev: Evidence,
    ability_id: Int,
    prompt_tag: Nat,
    tr_dispatch_fn: Option(Dispatch),
    outer: Evidence,
) ->{} Evidence
fn mask(ev: Evidence, ability_id: Int) ->{} Evidence
fn dup(ev: Evidence, ability_id: Int) ->{} Evidence
fn tail(ev: Evidence, slot: Int) ->{} Evidence
fn with_tail(ev: Evidence, slot: Int, tail: Evidence) ->{} Evidence
fn push(ev: Evidence, source: Evidence, ability_id: Int) ->{} Evidence
```

`lookup`은 가장 위 marker의 `prompt_tag`를, `lookup_tr`은 그 marker의 dispatch
closure를 돌려준다. `extend`는 같은 ability의 기존 marker를 새 marker의
`shadowed`로 두고 `outer` 인자를 marker에 기록한다. `mask`는 그 칸을 `shadowed`로
바꾸고, `shadowed`가 `None`이면 칸을 지운다. `dup`은 가장 위 marker의 복사본이
원본을 가리게 하며 복사본은 원본의 `outer`를 그대로 가진다. `with_tail`은 `slot` 칸에 `outer`가 `tail`인
marker를 두며, 그 칸에 있던 marker는 `shadowed`로 남기지 않는다. `tail`은 그 칸의
`outer`를, 칸이 없으면 `ev` 자신을 돌려준다.
`push`는 `source`의 가장 위 marker를 복사해 `ev`의 같은 ability 위에 얹으며 복사본은
원본의 `outer`를 가진다.

칸은 `ability_id`에 대한 이진 탐색으로 찾으며, 탐색은 tail position의 재귀다.
없는 ability를 `lookup`, `lookup_tr`, `mask`, `dup`, `push`하거나 dispatch
closure가 없는 marker에 `lookup_tr`하는 것은 compiler bug이며, runtime code는 그
실행을 [trap intrinsic](modules.md#trap-intrinsic) `trap_missing_ability`로
끝낸다. 범위 밖 칸을 읽어 trap을 일으키지 않는다.

#### Selection

Selection은 evidence 선택을 base evidence 없이 적은 값이다. 선택의 각 단계는
evidence 대신 selection에도 적용할 수 있고, 그렇게 만든 selection을 나중에 어떤 base
evidence에든 적용해 그 단계들이 만들었을 evidence를 얻는다. 같은 selection을 서로
다른 base evidence에 적용할 수 있다.

```text
Selection = { base: At(path) | Empty, stacks: [Stack], tails: [Attached] }
Stack     = { ability_id, dropped, pushed: [MarkerRef] }   // pushed의 첫 원소가 가장 위
MarkerRef = { path, ability_id, depth }
Attached  = { slot, selection }
```

- `base`는 selection이 출발하는 evidence다. `At(path)`는 base evidence에서 `path`의
  tail 칸을 차례로 따라간 evidence이고, `Empty`는 빈 evidence다.
- `Stack`은 그 ability의 marker를 위에서 `dropped`개 걷어낸 뒤 `pushed`를 얹는다는
  뜻이다. 아무것도 바꾸지 않는 `Stack`은 두지 않는다.
- `MarkerRef`는 base evidence에서 `path`를 따라간 evidence의 `ability_id` marker 가운데
  위에서 `depth`번째를 가리킨다. 언제나 base evidence 안의 marker를 가리키며 다른
  selection이 얹은 marker를 가리키지 않는다.
- `Attached`는 `slot` tail 칸에 붙인 selection이다.

Selection은 evidence, marker, closure를 담지 않는다. 수와 다른 selection만 담으므로
selection을 가진 값이 evidence를 붙잡아 두지 않는다.

`std::runtime::evidence::Selection` 모듈의 함수는 evidence 함수와 이름과 인자가 같다.
`unchanged`는 base evidence 자신이고 `empty`는 빈 evidence(`fresh`)다.

| 함수 | Selection `σ`에서 |
| --- | --- |
| `mask(σ, L)` | `L`의 `pushed`가 있으면 첫 원소를 빼고, 없으면 `dropped`를 하나 늘린다 |
| `dup(σ, L)` | `σ`에서 `L`의 가장 위 marker의 `MarkerRef`를 얹는다 |
| `push(σ, source, L)` | `source`에서 `L`의 가장 위 marker의 `MarkerRef`를 얹는다 |
| `tail(σ, slot)` | `slot`에 붙인 selection이 있으면 그 selection, 없으면 `base`의 `path`에 `slot`을 더한 selection |
| `with_tail(σ, slot, τ)` | `slot`에 `τ`를 붙인다. 이미 붙은 것은 대신한다 |

가장 위 marker의 `MarkerRef`는 `pushed`의 첫 원소이고, `pushed`가 비어 있으면 `base`의
`path`와 `dropped`로 만든다. 얹은 marker를 다시 얹으면 그 marker 자신의 `MarkerRef`를
쓰므로 `MarkerRef`가 사슬을 이루지 않는다. 마지막으로 걷어낸 marker를 다시 얹으면
`dropped`를 하나 줄인다. `tail`이 `base`의 칸을 고르면 `σ`의 `stacks`와 `tails`는 그
칸의 evidence에 닿지 않으므로 버린다. 따라서 한 selection은 자기가 닿는 marker와 tail
칸만 적는다. 걷어낸 것을 다시 얹거나, 얹은 것을 걷어내거나, 붙인 칸을 다시 붙이는
단계들은 되풀이해도 selection을 키우지 않는다. 되풀이할 때마다 marker를 하나씩 더
얹는 단계들은 evidence와 마찬가지로 selection도 키운다.

`instantiate(σ, ev)`는 `ev`를 base evidence로 `σ`가 가리키는 evidence를 만든다.
`base`의 evidence에서 `Stack`마다 `dropped`개를 `mask`하고 `pushed`를 아래 것부터
`push`한 뒤, `Attached`마다 그 selection을 `ev`로 instantiate해 `with_tail`한다. 붙인
selection으로 내려가는 이 재귀의 깊이는 selection의 중첩 깊이다.

Evidence에 단계 `p`를 적용한 것과 selection에 `p`를 적용한 것은 다음을 만족한다.

```text
instantiate(p(σ), ev) = p(instantiate(σ, ev))
```

이 등식은 오른쪽이 trap하지 않고 `tail`이 고르는 칸이 모두 그 evidence에 있을 때
성립한다. `base`가 `Empty`인 selection에서 얹은 marker가 없는 ability를 `mask`, `dup`,
`push`의 `source`로 읽거나 붙이지 않은 칸을 `tail`하는 것은 없는 ability를 읽는 것과
같은 compiler bug이며 `trap_missing_ability`로 끝난다.

IR에서 선택의 단계(`effect.mask`, `effect.dup`, `effect.tail`, `effect.with_tail`,
`effect.push`)는 evidence와 selection을 모두 받는다. Selection을 받은 단계는
selection을 내며 `source`와 `tail` operand도 selection이다. `effect.base_selection`은
`unchanged`, `effect.empty_selection`은 `empty`, `effect.instantiate`는
`instantiate`다. `effect.selection_after`는 selection 하나와 `evidence_plan`을 받아 그
selection 뒤에 plan을 적용한 selection을 낸다. `resolve_evidence`는 호출의
`evidence_plan`을 푸는 것과 같은 방법으로 이를 selection 위의 단계로 풀며, `fresh`는
`effect.empty_selection`이 된다. Target evidence lowering은 selection 위의 단계를
`std::runtime::evidence::Selection`의 같은 이름 함수 호출로 낮춘다.

<!-- markdownlint-disable-next-line MD033 -->
<a id="selection-층"></a>

#### Selection 층

Suffix 층은 자기 suffix를 가진 transfer의 선택을 재개 경로에서 다시 적용한다.
**Selection 층**은 suffix 없이 선택만 다시 적용하는 층이다. Completion을 더하지 않는
frame이며, 자기를 거쳐 재개되는 계산에 줄 evidence만 바꾼다. 어떤 transfer가 frame을
넘기고 어떤 transfer가 선택을 갖는지는
[frame을 그대로 넘기는 자리](#frame을-그대로-넘기는-자리)가 정한다.

```text
ContinuationFrame<R> = { done: Done<R>, dispatch: Dispatch<R>, selected: Selected<R>? }
Selected<R>          = { selection: Selection, beneath: Dispatch<R> }
```

`selected`가 null이 아닌 frame이 selection 층이다. `selection`은 층 아래의 frame이
받는 evidence를 base로, 이 층을 거쳐 재개되는 계산이 받을 evidence를 적은 것이다.
`beneath`는 층 아래 frame의 dispatcher다.

`ability.selected_frame`은 frame `F`와 선택 `p`에서 다음 frame을 만든다.

```text
(σ, beneath) = F.selected가 null이면 (unchanged, F.dispatch)
               아니면               (F.selected.selection, F.selected.beneath)
σ' = p(σ)
F' = { done: F.done, dispatch: selected_dispatch(σ', beneath), selected: { σ', beneath } }
```

`F`가 이미 selection 층이면 `F'`은 `F`를 감싸지 않고 `F`의 selection을 이어 쓴다.
따라서 frame을 넘기는 transfer가 선택을 가지고 되풀이되어도 층은 하나이고,
dispatcher를 거치는 단계 수가 늘지 않는다. `σ'`의 크기는
[Selection](#selection)의 규칙을 따른다.

`selected_dispatch(σ, beneath)`는 operation을 `beneath`로 넘기되 resumption을 바꿔
넘긴다. 바꾼 resumption은 재개될 때 받은 evidence `s`와 frame `G`로 층을 다시 만들고
원래 resumption을 부른다.

```text
G' = { done: G.done, dispatch: selected_dispatch(σ, G.dispatch), selected: { σ, G.dispatch } }
resume(instantiate(σ, s), G', value)
```

`s`와 `G`는 층 아래의 frame이 재개되며 받은 것이므로 `σ`의 base는 `s`다. Selection
층은 `Done`을 바꾸지 않는다. 완료는 층 아래 frame의 `Done`으로 곧바로 간다.

### `ability.handle_dispatch`

`ability.handle_dispatch`는 `lower_continuation_frames`가 `ability.handle`과 handle
층의 재개에서 만드는 delimiter이며 runtime dispatch loop가 아니다. Effect 발생 시점에서
이미 handler closure로 tail-call되므로,
`resolve_evidence`가 body의 evidence 인자를 명시적인 extended evidence로 대체한 뒤,
`lower_handle_dispatch`는 resultless body를 바깥 block에 옮기고 delimiter를 제거한다.
정상 완료와 resume하지 않는 handler exit의 transfer는 shared CPS legalization과
frame 펼치기가 구성한다.

<!-- markdownlint-disable-next-line MD033 -->
<a id="shared-middle-end-pipeline"></a>

## 공통 middle-end 파이프라인

모든 source 함수는 같은 shared route를 거쳐 target ABI boundary를 통과한다. Class
특수화가 convention을 정한 뒤 `tribute_control_to_cps`가 CPS로 적법화하고,
`lower_ability_call`, `resolve_evidence`, `lower_handle_dispatch`가 effect ABI를
만든다. 구체적인 pass 순서는 [lowering.md](lowering.md#pipeline-order)가 정한다.
Root wrapper의 생성은 exact root contract에 따르며, 별도의 호환 closure-lowering
경로는 두지 않는다.

`tribute_control_to_cps`의 출력은 physical `func.*`/`closure.*` callable 표면,
추상 frame 표면, logical `ability.*` dispatch 표면이다. `lower_continuation_frames`의
출력에는 추상 frame 표면 대신 nominal frame layout, frame closure, `effect.dispatch_cps`,
`ability.handle_dispatch`가 있다. Shared ability/evidence pass와 strict target
ABI validation은 `closure.closure` type의 callable과 closure transfer의 convention을
그대로 소비한다. 그 뒤 경계 안에서 closure operation과 모든 type-bearing storage
surface를 [closure 저장 layout](tribute-dialects.md#closure-저장-layout)으로 함께
바꾸고 target evidence/runtime lowering이 이를 소비한다. 경계 이후의 proper tail
transfer lowering은 이 layout을 명시적 layout 식별자로 구별하며 이름으로 판별하지
않는다. Closure lowering이
`closure.new`를 capture layout 할당으로 바꾸면 남은 사용처는
`core.unrealized_conversion_cast`로 exact closure type을 유지한다. Storage
finalization이 closure type을 closure base로 바꾸면 이 cast는 capture layout에서
base로의 upcast가 된다.
Pack에 별도 provenance 속성을 붙이지 않으며, 이는 semantic type equivalence를
만들지 않는다.

## Effect ABI Boundary

The `effect` dialect is the target-independent boundary between language
semantics and concrete runtime layout.

Operations:

- `effect.extend(evidence, prompt_tag, tr_dispatch_fn, outer)
  { ability } -> evidence`
- `effect.mask(evidence) { ability } -> evidence`
- `effect.dup(evidence) { ability } -> evidence`
- `effect.tail(evidence) { index } -> evidence`
- `effect.with_tail(evidence, tail) { index } -> evidence`
- `effect.push(evidence, source) { ability } -> evidence`
- `effect.dispatch_tail(evidence, payload) { ability, op_name } -> result`
- `effect.dispatch_cps(evidence, dispatch, resume, payload)
  { ability, op_name, answer_type } -> ()`
- `effect.base_selection() -> selection`, `effect.empty_selection() -> selection`
- `effect.selection_after(selection) { evidence_plan } -> selection`
- `effect.instantiate(selection, evidence) -> evidence`

Rules:

- The `evidence`, `tail`, and `source` operands of `effect.mask`,
  `effect.dup`, `effect.tail`, `effect.with_tail`, and `effect.push` are
  either all evidence or all [selections](#selection), and the result has
  the type of the `evidence` operand.
- Every other `evidence`, `outer`, `tail`, and `source` operand has the evidence
  type, and an evidence result has the type of its `evidence` operand.
  `prompt_tag` is `core.i32`, and each dispatch `payload` and the
  `effect.dispatch_tail` result are `tribute_rt.anyref`. The operation schemas
  check this.
- `ability.perform` and `ability.call` are illegal after the shared
  ability-dispatch lowering boundary.
- `effect.*` operations may remain after shared lowering and before
  backend-specific effect ABI lowering.
- `effect.dispatch_cps`는 control result를 만들지 않으며 backend lowering은
  handler-dispatch closure로 proper indirect tail transfer한다.
- Backend-ready conversion targets must reject residual `effect.*` operations.
- Shared passes must not inspect Marker field numbers, handler-table storage
  layout, closure field positions, or backend function-pointer representation.
- Payload value는 shared dispatch lowering에서 canonical operation product 하나로
  pack한다. Zero/one argument도 같은 product contract를 사용하며 null 또는 in-band
  sentinel로 대체하지 않는다. 각 field를 dynamic storage에 맞춘 뒤 product 전체를
  `anyref`로 erase한다. Frontend는 source-logical `tribute_control.perform`의
  개별 operand를 유지한다. Handler unpacking은 같은 exact product layout을 쓴다.

## Backend Implications

### Native

Native effect ABI lowering은 `effect.*`를 evidence runtime 항목 호출, closure
decomposition, indirect call로 변환한다. Evidence는 일반 managed 배열이고 marker는
일반 struct이므로 그 ownership은 다른 값과 같이 [typed ownership plan](rc.md#evidence)이
정한다.

### WasmGC

WasmGC도 같은 shared middle-end와 evidence lowering을 사용한다. Evidence
lowering(`evidence_lowering`)은 target과 무관한 pass로, representation/ABI 경계
안에서 두 target의 `effect.*`를 같은 구조로 낮춘다.
`effect.extend`, `effect.mask`, `effect.dup`, `effect.tail`,
`effect.with_tail`, `effect.push`는 각각 같은 이름의 runtime 항목 호출이 되고
([selection](#selection) 위의 단계와 selection operation은
`std::runtime::evidence::Selection`의 항목 호출이 된다),
`effect.dispatch_tail` / `effect.dispatch_cps`는 `lookup_tr` / `lookup` 호출, closure
field 접근, `func.call_indirect` 또는 proper-tail `func.tail_call_indirect`가 된다.
Wasm dialect lowering이 이를 `wasm.call_indirect` /
`wasm.return_call_indirect`로 바꾼다. Runtime 항목은 다른 source 함수처럼 GC 배열과
struct 위의 `wasm.func`로 compile된다.

Marker는 `outer: Slots(Marker)`로 자기 배열을 담으므로 그대로 쓰면 재귀 GC 타입이
된다. Wasm target은 원소가 참조인 배열을 struct field에 `arrayref`로 저장하고 읽을
때 구체 배열로 cast하며([GC 배열 표현][wasm-gc-arrays]), evidence 배열의 원소는
`structref`로 저장한다. Evidence 값은 object 접근이 모두 Wasm 연산으로 바뀔 때까지
`heap.box<adt.array<..>>` 타입을 유지하고, 그 뒤 한 번에 `wasm_gc.array<wasm.structref>`로
바뀐다.

[wasm-gc-arrays]: wasm-backend.md#structural-gc-타입과-descriptor-필드
