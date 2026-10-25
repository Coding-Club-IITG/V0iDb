{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  packages = with pkgs; [
    cmake
    ninja
    gcc
    gtest
    gbenchmark
    llvmPackages_21.clang-tools
    llvmPackages_21.clang
    python3
  ];

  CMAKE_TOOLCHAIN_FILE = pkgs.writeText "vdb-toolchain.cmake" ''
    set(CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES
      "${pkgs.lib.getDev pkgs.gtest}/include"
      "${pkgs.lib.getDev pkgs.gbenchmark}/include"
    )
  '';
}
