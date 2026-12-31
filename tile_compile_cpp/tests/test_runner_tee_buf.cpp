#include <catch2/catch_test_macros.hpp>

#include "../apps/runner_shared.hpp"

#include <ostream>
#include <sstream>
#include <streambuf>

namespace {

/// Takes `room` characters, then fails like a file on a full disk.
class FullBuf : public std::streambuf {
public:
  explicit FullBuf(int room) : room_(room) {}

protected:
  int overflow(int c) override { return room_-- > 0 ? c : traits_type::eof(); }
  int sync() override { return room_ > 0 ? 0 : -1; }

private:
  int room_;
};

} // namespace

TEST_CASE("The event log goes on when stdout fails", "[runner][events]") {
  FullBuf out(5);
  std::stringbuf log;
  tile_compile::runner::TeeBuf tee(&out, &log);
  std::ostream stream(&tee);
  stream << "phase_start" << std::endl;
  stream << "phase_end \xff" << std::endl;
  REQUIRE(stream.good());
  REQUIRE(log.str() == "phase_start\nphase_end \xff\n");
}

TEST_CASE("A failed flush of stdout does not end the event log", "[runner][events]") {
  FullBuf out(0);
  std::stringbuf log;
  tile_compile::runner::TeeBuf tee(&out, &log);
  std::ostream stream(&tee);
  stream << std::flush << "run_end" << std::flush;
  REQUIRE(stream.good());
  REQUIRE(log.str() == "run_end");
}

TEST_CASE("A full event log is still told", "[runner][events]") {
  std::stringbuf out;
  FullBuf log(3);
  tile_compile::runner::TeeBuf tee(&out, &log);
  std::ostream stream(&tee);
  stream << "run_start" << std::flush;
  REQUIRE_FALSE(stream.good());
}
