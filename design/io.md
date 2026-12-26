# Basic I/O

> 이 문서는 Tribute의 builtin ambient `Io` ability와 기본 표준 입출력 API를
> 정의한다.

## Goals

- 외부 입출력을 ability row에서 추적한다.
- `print`, `print_line`, `read_line`을 일반 함수 API로 제공한다.
- 런타임 경계인 `Io`와 사용자가 처리할 수 있는 algebraic ability를 구분한다.
- Native와 Wasm이 같은 source API와 target-independent I/O boundary를 사용한다.

사용자가 정의한 ability로 host 기능을 여는 일반 모델은
[host-interface.md](host-interface.md)가 정한다.

표준 라이브러리는 별도의 `Console` ability를 제공하지 않는다. 테스트 가능한
추상화가 필요한 프로그램은 `Logger`, `Terminal` 같은 application-specific
ability를 정의하고 handler에서 `std::io` 함수를 호출할 수 있다.

## Public API

The `std::io` module exports:

```rust
// Io is a virtual, compiler-owned builtin export.
// No source `ability` declaration or synthetic AST node exists.

pub struct SystemError {
    pub code: Int
    pub message: String
}

pub enum Error {
    EndOfFile
    InvalidEncoding
    System(SystemError)
}

pub fn print(message: String) ->{Io} Nil
pub fn print_line(message: String) ->{Io} Nil
pub fn read_line() ->{Io, Throw(Error)} String
```

사용자는 resolver가 제공하는 `std::io::Io`를 `use std::io::Io` 또는 qualified
ability annotation으로 참조한다. `Io`를 사용하기 위해 별도의 ability를 선언하지 않는다.

API 이름은 Tribute의 일반 함수 naming을 따른다. 개행을 추가하는 함수는
`println`이 아니라 기존 이름인 `print_line`을 사용한다.

## `Io`: Builtin Ambient Ability

`std::io::Io`는 operation이 없는 compiler-owned builtin ability다. 타입
시스템은 일반 effect label처럼 전파하고 ability annotation과 diagnostic에
표시한다.

```rust
fn greet(name: String) ->{Io} Nil {
    print("Hello, ")
    print_line(name)
}
```

`Io`의 ambient 성질은 다음과 같다.

- 사용자는 `Io`를 handler로 제거할 수 없다.
- `main`에 처리되지 않은 채 남을 수 있는 terminal effect다.
- `Io`를 요구하는 함수는 runtime/host I/O boundary를 호출할 수 있다.
- ambient ability를 선언하는 사용자 문법은 제공하지 않는다.
- 사용자가 정의한 `ability Io {}`는 별개의 일반 ability이며 ambient가 아니다.

Compiler는 이름 문자열만 비교하지 않고 canonical builtin identity
`std::io::Io`를 등록하여 이 성질을 판정한다.

`Io`의 semantic identity는 source ability identity와 구분되는 compiler-owned
builtin discriminator를 가진다. Resolver는 `std::io::Io`를 virtual builtin binding으로
노출하므로 `use std::io::Io`와 qualified ability annotation은 일반 module export처럼
동작하지만, 사용자 AST에 synthetic `ability` declaration을 삽입하지 않는다. 따라서
사용자가 선언한 `ability Io {}`는 이름이 같아도 builtin metadata를 얻지 않는다.

이 virtual binding은 아직 file-based module loader를 요구하지 않는다. 이후 기본 I/O
함수와 오류 타입은 embedded standard-library source의 `std::io` module로 제공하지만,
`Io`의 ambient 성질은 source declaration이 아니라 builtin identity에 연결한다. Source
module export와 virtual `Io` binding은 resolver의 동일한 `std::io` namespace에서
결합된다. Builtin identity는 frontend 판정용이며 runtime ability ID나 Evidence marker를
암시하지 않는다.

## Calling Convention

`Io`를 요구하는 함수와 `read_line`처럼 실패할 수 있는 operation을 수행하는 함수가
어떤 호출 규약을 쓰는지는 [CPS 전략](cps-effects.md#호출-규약)이 정한다. 언어
수준에서 `Io`는 handler 없이 수행할 수 있는 ambient ability라는 점만 정한다.

## Entrypoint

`main`은 command 형태의 host가 부르는 [entrypoint](host-interface.md#entrypoint)이며
`Nil`이나 `Int`를 반환해야 한다. 모든 residual effect는 오류이지만 builtin `std::io::Io`와
[host가 처리하는 ability](host-interface.md#host가-처리하는-ability)는 예외적으로 허용한다.

```rust
fn main() ->{Io} Nil {
    print_line("Hello")
}
```

`main`의 결과는 프로그램의 종료 코드를 정한다.

- `Nil`을 반환하는 `main`은 종료 코드 0으로 끝난다.
- `Int`를 반환하는 `main`은 그 값을 종료 코드로 삼는다. Host가 종료 코드로 나타낼 수
  있는 범위는 host가 정한다. POSIX host는 값의 하위 8 bit만 전한다.
- 종료 코드는 `main`이 정상 반환할 때만 정해진다. 실행 도중에 프로그램을 끝내는
  source API는 없으므로, 종료 코드를 정하는 프로그램은 그 값을 `main`까지 돌려준다.

```rust
fn main() ->{Io} Int {
    case run() {
        True -> +0
        False -> +1
    }
}
```

`Int`를 반환하는 `main`은 native target만 지원한다. Wasm target은
representation/ABI 경계의 출구 검증에서 거부한다.

## Command-line Arguments

`std::env` module은 host가 프로그램에 넘긴 명령줄 인자를 노출한다.

```rust
pub fn args() ->{Io} List(String)
```

- 결과의 첫 원소는 프로그램을 부른 이름이고, 나머지는 host가 넘긴 순서의 인자다.
  Host가 프로그램 이름을 넘기지 않으면 빈 list다.
- 인자는 host가 정하므로 `args`는 `Io`를 요구한다. 한 실행 동안 결과는 바뀌지 않는다.
- 유효한 UTF-8이 아닌 인자는 유효하지 않은 byte sequence마다 U+FFFD로 바꾼
  `String`이 된다. `args`는 실패하지 않는다.

`args`는 native target만 지원한다. Wasm target은 `args`를 쓰는 프로그램을 검증에서
거부한다.

Native와 Wasm entrypoint는 target에 맞는 initial evidence를 만들어 `main`에
전달한다. 현재 representation에서는 empty evidence로
충분하지만 이를 source-level ABI로 고정하지 않는다. 처리되지 않은 `Throw(Error)`나
host가 처리할 수 없는 사용자 ability가 남아 있으면 frontend가 backend lowering 전에
거부한다.

## `read_line` Contract

```rust
fn read_line() ->{Io, Throw(std::io::Error)} String
```

- 반환하는 문자열에서 line ending (`\n` 또는 `\r\n`)을 제거한다.
- 빈 줄은 빈 `String`을 정상 반환한다.
- EOF 전에 일부 문자를 읽었다면 line ending이 없어도 마지막 줄로 반환한다.
- 아무 문자도 읽지 못한 상태에서 EOF에 도달하면 `Error::EndOfFile`을 throw한다.
- 입력이 유효한 UTF-8이 아니면 `Error::InvalidEncoding`을 throw한다.
- OS 또는 host I/O 실패는 `Error::System`으로 변환한다.

EOF는 runtime failure와 같은 `Throw(Error)` 채널을 사용하므로 반환 타입을
`Option(String)`으로 만들지 않는다. `Abort`는 EOF를 나타내지 않는다.

## Runtime Boundary

Public API는 `extern "C"`, WASI import, `__print_line` 같은 target detail을
노출하지 않는다. Shared lowering은 동적 byte를 읽고 쓸 수 있는
target-independent I/O boundary를 생성한다. Boundary는 `Bytes` 값이 아니라
[byte 배열](types.md#bytearray)과 범위를 주고받으므로, target은 `Bytes`의 layout을
알 필요가 없다.

```text
tribute_io.write(data: ByteArray, start: Nat, len: Nat, newline: Bool)
tribute_io.read_line() -> ReadLineResult

ReadLineResult =
    Line(valid_utf8: ByteArray)
  | EndOfFile
  | InvalidEncoding
  | System(code: Int, message_utf8: ByteArray)
```

Embedded `std::io` source는 `String::to_bytes`로 rope를 flatten한 뒤 그 `Bytes`의
배열과 범위(`Bytes::Repr`의 `data`, `start`, `len`)로 `write`를 호출한다.
`write`는 `data`를 빌리며, 범위가 배열 밖이면 실행을 끝낸다. `write`는 값을 돌려주지
않는다. IR에서 `start`와 `len`은 `core.index`, `newline`은 `core.i1`이므로, stub
호출을 `write`로 바꾸는 lowering이 `Nat` 위치를 `core.index`로 넓히고 stub의 `Nil`
결과 자리에 nil 값을 만든다. `read_line`의 `Line`
payload와 `System` message는 boundary가 유효한 UTF-8임을 보장하므로 source
wrapper가 배열 전체를 보는 `Bytes`를 만들어
`String::from_bytes`로 감싼다. 나머지 status는 `std::io::Error`로 변환하여
`Throw(Error)` operation을 호출한다.

`tribute_io.*`는 shared IR operation이며 public source symbol이 아니다. Embedded source가
사용하는 private runtime bridge stub은 frontend lowering에서 이 operation으로 즉시 바뀌고,
target pipeline 이전에는 제거된다. Shared contract는 target ABI를 포함하지 않으며,
지원하는 native와 Wasm operation만 각 target boundary에서 완전히 소비된다. Wasm
`read_line`은 해당 lowering이 구현되기 전까지 지원하지 않으며 검증에서 거부한다.

명령줄 인자는 shared IR operation을 거치지 않는다. Embedded `std::env` source가 runtime
library의 C 선언 두 개를 직접 부른다. 하나는 프로그램 이름을 포함한 인자의 수를
돌려주고, 다른 하나는 주어진 위치 인자의 byte를 새 byte 배열로 돌려준다. Runtime은 그
byte가 유효한 UTF-8임을 보장하며, 유효하지 않은 sequence는 U+FFFD로 바꾼다. Source는
인자의 수만큼 배열을 받아 `List(String)`을 만든다. 이 선언을 바인딩하지 않는 target은
그 선언을 참조하는 프로그램을 representation/ABI 경계의 출구 검증에서 거부한다.

- Native lowering은 `tribute-runtime`의 stdin/stdout ABI로 변환한다.
- Wasm lowering은 현재 backend가 지원하는 WASI 또는 custom host import로 변환한다.
- WASI preview2/component model 전환은 이 source API와 독립적인 후속 backend
  작업이다.

### Wasm Runtime Boundary

Wasm backend의 `Bytes`는 WasmGC `array i8`과 범위 시작/길이를 field로 가진 표현
struct의 값이며, 다른 사용자 struct와 같은 GC 타입을 쓴다
([string.md](string.md#bytes-1)). WASI preview1 `fd_write`의 iovec은 linear
memory에 있어야 하므로 GC array reference를 직접 전달할 수 없다. 첫 구현은
instance-local linear scratch buffer를 사용한다.

- 출력할 `Bytes` slice를 GC array에서 scratch buffer로 복사한다.
- `print_line`은 payload 끝에 `\n` 하나를 붙여 하나의 연속 구간으로 쓴다.
- iovec과 `nwritten` cell도 compiler가 예약한 linear memory에 둔다.
- payload가 현재 scratch capacity보다 크면 checked arithmetic으로 필요한 page 수를
  계산해 memory를 grow한다. 실패는 현재 trap으로 처리한다.
- `fd_write`가 partial write를 반환하면 iovec의 pointer/length를 갱신하여 남은 구간을
  다시 쓴다. interrupt는 재시도하고 다른 host failure는 source-level `Throw`로
  노출하지 않는다.
- scratch pointer는 동기 host call 동안만 유효하며 host가 보관해서는 안 된다.
- buffer는 instance 안에서 재사용한다. 현재 실행 모델은 single-threaded이며 threads나
  reentrant host callback은 별도 정책이 필요하다.

이 선택은 `tribute_io.write`의 target lowering 내부에만 존재한다. 이후 WASI
preview2/component model이나 custom host import로 교체해도 source API와 shared IR
boundary는 바뀌지 않는다. Wasm의 public I/O 지원은 동적 출력에 한정하며 `read_line`은
지원하지 않는다.

### Native Runtime ABI

Native lowering은 다음 private C ABI를 사용한다. 이 ABI는 source API가 아니며
`tribute-runtime`과 native compiler pipeline 사이에서만 공유된다.

```text
__tribute_io_write(data: *const ByteArray, start: usize, len: usize, newline: u32) -> void
__tribute_io_read_line() -> *mut NativeReadLineResult
__tribute_io_read_line_result_dealloc(result: *mut NativeReadLineResult) -> void
__tribute_env_set_args(argc: i32, argv: *const *const u8) -> void
__tribute_env_arg_count() -> u32
__tribute_env_arg(at: u32) -> *mut ByteArray

NativeReadLineResult = repr(C) {
    tag: u32,                  // 0 Line, 1 EOF, 2 InvalidEncoding, 3 System
    code: i32,                // System에서만 사용
    bytes: *mut ByteArray,    // Line에서만 사용
    message: *mut ByteArray,  // System에서만 사용, valid UTF-8
}
```

`ByteArray`는 [byte 배열](rc.md#bytes) 객체의 payload(`[len: i64] [bytes...]`)다.
`__tribute_io_write`는 `data`를 호출 동안 빌리고 `[start, start + len)`를 쓴다.
Runtime은 범위가 배열 안인지 검사하고, 벗어나면 실행을 끝낸다.

Runtime은 Tribute enum, struct, `Bytes`를 직접 생성하지 않으며, 직접 할당하는 RC 객체는
예약 RTTI index의 byte 배열뿐이다. Native lowering이 descriptor의 필드를 읽어
`std::io::ReadLineResult` ADT를 만들고 descriptor를 즉시 해제한다. `bytes`와
`message`는 unit 하나를 가진 byte 배열이며, 해당 variant로 소유권이 이전된다.
사용하지 않는 pointer field는 null이다.

Native 진입점 `main`은 C의 `argc`와 `argv`를 받아, 다른 runtime 호출보다 먼저
`__tribute_env_set_args`로 넘긴다. Runtime은 `argv`를 복사하지 않고 process가 끝날
때까지 유효하다고 가정한다. `__tribute_env_arg`는 unit 하나를 가진 새 byte 배열을
돌려주고 그 소유권을 호출자에게 넘긴다. `at`이 `argc` 이상이면 실행을 끝낸다. 진입점은
root wrapper의 결과가 `Int`이면 그 값을, `Nil`이면 0을 C `main`의 결과로 돌려준다.

`newline`은 native ABI에서 `u32` 0/1로 전달한다. Runtime은 byte 범위를 먼저 모두
쓰고, 값이 1일 때만 `\n` 하나를 추가한다.

`String` 출력은 rope를 `Bytes` chunk로 순회하거나 flatten하여 처리할 수 있지만,
source-level `Io` 계약과 target-independent boundary는 어느 표현을 선택하든
동일해야 한다. Wasm도 문자열 literal뿐 아니라 동적으로 만든 `String`을 출력할
수 있어야 한다.

## Validation

- `Io`가 일반 함수 호출을 통해 전파된다.
- `{Io}` 함수는 evidence를 받지만 중단되지 않는다.
- `{Io, Throw(Error)}` 함수는 중단될 수 있다.
- `main ->{Io} Nil`은 허용되고 다른 residual ability는 거부된다.
- `main`의 결과는 `Nil`과 `Int`만 허용되고, `Int` 결과가 종료 코드가 된다.
- `args`는 프로그램 이름과 host가 넘긴 인자를 순서대로 돌려준다.
- 사용자가 정의한 같은 이름의 ability는 ambient로 취급되지 않는다.
- `print`는 개행을 추가하지 않고 `print_line`은 정확히 하나 추가한다.
- `read_line`은 빈 줄, 마지막 unterminated line, EOF, invalid UTF-8, system error를
  구분한다.
- Native와 Wasm 모두 동적 `String` I/O를 처리한다.
