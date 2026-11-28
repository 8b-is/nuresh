class Nuresh < Formula
  desc "Bare-metal Rust + ARM64 NEON assembly accelerator & Nushell plugin"
  homepage "https://8b-is.github.io/nuresh"
  url "https://github.com/8b-is/nuresh/archive/refs/tags/v0.2.0.tar.gz"
  sha256 "53551031994112fc01049b207b1618c62ae1bad4e08d7bb90471093a3516fff1"
  license any_of: ["MIT", "Apache-2.0"]
  head "https://github.com/8b-is/nuresh.git", branch: "main"

  depends_on "rust" => :build

  def install
    ENV["RUSTFLAGS"] = "-Ctarget-cpu=native" if Hardware::CPU.arm?
    system "cargo", "install", *std_cargo_args(path: "crates/nuresh")
    system "cargo", "install", *std_cargo_args(path: "crates/nu_plugin_nuresh")
  end

  def caveats
    <<~EOS
      To register the bare-metal ARM64 NEON plugin inside Nushell, run:
        plugin add #{HOMEBREW_PREFIX}/bin/nu_plugin_nuresh

      Then open a new Nushell session and try:
        nuresh bench
        nuresh wc README.md
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/nuresh --version")
    (testpath/"sample.txt").write("hello\nnuresh\nneon\n")
    assert_match(/^3\t/, shell_output("#{bin}/nuresh wc #{testpath}/sample.txt"))
  end
end
