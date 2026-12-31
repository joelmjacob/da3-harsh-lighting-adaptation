# =============================================================================
# File        : run_modelsim.ps1
# Description : One-command reproducible ModelSim Intel FPGA Starter Edition
#               2020.1 lint + compile + self-checking verification runner.
# Usage       :
#   .\sim\run_modelsim.ps1                 # lint + unit + default + compact BRAM configs
#   .\sim\run_modelsim.ps1 -FullFrame      # also runs eth3d 504x266, lunar 504x504, corner 504x280
# =============================================================================
param(
    [switch]$FullFrame
)

$ErrorActionPreference = "Stop"
$SimDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $SimDir

try {
    if (Test-Path "work") { Remove-Item -Recurse -Force "work" }
    vlib work | Out-Null

    $RtlFiles = @(
        "../rtl/pkg/gs_calib_pkg.sv",
        "../rtl/common/round_shift_sat.sv",
        "../rtl/common/stream_fifo.sv",
        "../rtl/common/line_buffer_delay.sv",
        "../rtl/frontend/ln_clz_lut.sv",
        "../rtl/frontend/cue_extract.sv",
        "../rtl/frontend/hist64_median.sv",
        "../rtl/frontend/analytic_mode1.sv",
        "../rtl/cnn/win3x3_dil_gen.sv",
        "../rtl/cnn/win2x2_s2_gen.sv",
        "../rtl/cnn/bilinear_2x_up.sv",
        "../rtl/cnn/cnn_weight_bank.sv",
        "../rtl/cnn/ctx_res_block_ii32.sv",
        "../rtl/cnn/cnn_engine_ii8.sv",
        "../rtl/ctrl/axi_lite_csr.sv",
        "../rtl/top/glare_shadow_conf_calib_top.sv",
        "axi_protocol_checker.sv",
        "tb_unit_primitives.sv",
        "tb_glare_shadow_top.sv"
    )

    Write-Host "=== Compiling + Linting SystemVerilog RTL + Testbenches (ModelSim 2020.1) ==="
    & vlog -sv -lint +acc=rn $RtlFiles
    if ($LASTEXITCODE -ne 0) { throw "vlog compilation failed ($LASTEXITCODE)" }

    Write-Host "`n=== Suite 1: Unit Primitives (8 suites incl. REG_EN=1, DIL=2 EXTRA_BANKS=0) ==="
    $unitOut = & vsim -c -do "run -all; quit -f" work.tb_unit_primitives
    $unitOut | Write-Host
    if (($unitOut -join "`n") -notmatch "\[PASS\] tb_unit_primitives: ALL 8 unit suites passed") {
        throw "tb_unit_primitives FAILED!"
    }

    Write-Host "`n=== Suite 2: Default Config (EXTRA_BANKS=1, INCLUDE_DEPTH_FIFO=1) ==="
    $topOut = & vsim -c "-GODD_REF_EXT=336" "-GEXTRA_BANKS_TB=1" "-GINCLUDE_DEPTH_TB=1" `
        -do "run -all; quit -f" work.tb_glare_shadow_top
    $topOut | Write-Host
    if (($topOut -join "`n") -notmatch "\[OVERALL PASS\] tb_glare_shadow_top") {
        throw "tb_glare_shadow_top (default) FAILED!"
    }

    Write-Host "`n=== Suite 3: Compact BRAM Config (EXTRA_BANKS=0, INCLUDE_DEPTH_FIFO=0) ==="
    $cmpOut = & vsim -c "-GODD_REF_EXT=336" "-GEXTRA_BANKS_TB=0" "-GINCLUDE_DEPTH_TB=0" `
        -do "run -all; quit -f" work.tb_glare_shadow_top
    $cmpOut | Write-Host
    if (($cmpOut -join "`n") -notmatch "\[OVERALL PASS\] tb_glare_shadow_top") {
        throw "tb_glare_shadow_top (compact) FAILED!"
    }

    if ($FullFrame) {
        $cases = @(
            @{ Name="eth3d_v0";  W=504; H=266; RefU16=65520 }, # -16 Q4.8
            @{ Name="lunar_pit"; W=504; H=504; RefU16=65520 }, # -16 Q4.8
            @{ Name="corner_v0"; W=504; H=280; RefU16=64784 }  # -752 Q4.8
        )
        foreach ($c in $cases) {
            Write-Host "`n=== Full-Frame Regression: $($c.Name) ($($c.W)x$($c.H), ref_u16=$($c.RefU16)) ==="
            $ffOut = & vsim -c `
                "-GH_MAX_TB=$($c.H)" "-GW_MAX_TB=$($c.W)" `
                "-GIMG_W_TB=$($c.W)" "-GIMG_H_TB=$($c.H)" `
                "-GREF_EXT_TB=$($c.RefU16)" "-GRUN_EXT_TESTS=0" `
                "-GVEC_IN=../hw_golden/vectors/$($c.Name)_in.mem" `
                "-GVEC_EXP0=../hw_golden/vectors/$($c.Name)_mode0_exp.mem" `
                "-GVEC_EXP1=../hw_golden/vectors/$($c.Name)_mode1_exp.mem" `
                "-GVEC_EXP2=../hw_golden/vectors/$($c.Name)_exp.mem" `
                -do "run -all; quit -f" work.tb_glare_shadow_top
            $ffOut | Write-Host
            if (($ffOut -join "`n") -notmatch "\[OVERALL PASS\] tb_glare_shadow_top") {
                throw "Full-frame regression $($c.Name) FAILED!"
            }
        }
    }

    Write-Host "`n[ALL REQUESTED MODELSIM SUITES PASSED]" -ForegroundColor Green
}
finally {
    Pop-Location
}
