// galaxy_model.glsl — espelho em f32 de crates/sv-galaxy/src/model.rs (densidade estelar por
// população e poeira da Via Láctea, em forma fechada). Trecho para ser incluído num shader
// (sem #version). Todos os símbolos têm prefixo GM_/gm_.
//
// Referencial de mundo: parsecs, centro galáctico na origem, disco no plano XY, Sol em
// (-8178, 0, 20.8). As constantes abaixo são AS MESMAS de model.rs; o teste `glsl_constants_match`
// compara cada `const float GM_*` com o valor do lado Rust (inclusive as normalizações derivadas).
//
// Populações: 0 disco fino jovem, 1 fino intermediário, 2 fino velho, 3 disco espesso, 4 bojo/barra,
// 5 halo. Densidades em estrelas/pc³; poeira em mag(V)/pc.

const int GM_N_POP = 6;

const float GM_R0 = 8178.0;
const float GM_THIN_RD = 2600.0;
const float GM_THICK_RD = 2000.0;
const float GM_DISK_HZ_0 = 65.0;
const float GM_DISK_HZ_1 = 150.0;
const float GM_DISK_HZ_2 = 300.0;
const float GM_DISK_HZ_3 = 900.0;
const float GM_THIN_HOLE_0 = 0.92;
const float GM_THIN_HOLE_1 = 0.75;
const float GM_THIN_HOLE_2 = 0.0;
const float GM_R_HOLE = 3000.0;

// Braços espirais (model.rs: ARMS/ArmW/spiral): trechos log-espirais de Reid et al. 2019 com
// extensões, irregularidades determinísticas e normalização pela média azimutal do anel.
const float GM_ARM_AMP_0 = 0.92;
const float GM_ARM_AMP_1 = 0.35;
const float GM_ARM_AMP_2 = 0.1;
const float GM_ARM_FLOOR_0 = 0.03;
const float GM_ARM_FLOOR_1 = 0.03;
const float GM_ARM_FLOOR_2 = 0.03;
const float GM_ARM_FLOOR_3 = 0.03;
const float GM_ARM_DEPLETE_0 = 1.0;
const float GM_ARM_DEPLETE_1 = 1.0;
const float GM_ARM_DEPLETE_2 = 0.0;
const float GM_ARM_MEAN_DR = 400.0;
const float GM_ARM_R_CUT_0 = 800.0;
const float GM_ARM_R_CUT_1 = 1600.0;
const float GM_ARM_WOB_0 = 0.035;
const float GM_ARM_WOB_1 = 0.02;
const float GM_ARM_WIDTH_VAR = 0.25;
const float GM_ARM_MOD_0 = 0.25;
const float GM_ARM_MOD_1 = 0.15;
const float GM_FEATHER_K = 40.0;
const float GM_FEATHER_DT = 0.6;
const float GM_FEATHER_AMP = 0.4;
const float GM_FEATHER_REACH = 1.5;
const float GM_DUST_LANE_OFS = 0.7;
const float GM_DUST_LANE_W = 1.0;
const float GM_LONG_BAR_AMP_0 = 0.0;
const float GM_LONG_BAR_AMP_1 = 0.4;
const float GM_LONG_BAR_AMP_2 = 0.6;
const float GM_LONG_BAR_R_0 = 1000.0;
const float GM_LONG_BAR_R_1 = 2200.0;
const float GM_LONG_BAR_R_2 = 4300.0;
const float GM_LONG_BAR_R_3 = 5400.0;
const float GM_LONG_BAR_INV_MEAN = 5.092152292152292e0;
// Por volta de braço (rad, ln pc; ArmW em model.rs; a volta 4 é a 2ª do Norma–Externo, β − 2π).
// Gerado por `cargo run --release -p sv-galaxy --example diagnostics -- glsl`.
const int GM_N_WIND = 6;
const float GM_WIND_B_MIN[GM_N_WIND] = float[GM_N_WIND](-4.363323129985824, -2.181661564992912, -2.443460952792061, -7.155849933176751, -7.155849933176751, -0.6108652381980153);
const float GM_WIND_B_MAX[GM_N_WIND] = float[GM_N_WIND](1.9198621771937625, 4.014257279586958, 3.7524578917878086, 1.0471975511965976, 1.0471975511965976, 0.9599310885968813);
const float GM_WIND_TAU_OUT[GM_N_WIND] = float[GM_N_WIND](1.0471975511965976, 0.8726646259971648, 0.8726646259971648, 0.8726646259971648, 0.8726646259971648, 0.4363323129985824);
const float GM_WIND_TAU_IN[GM_N_WIND] = float[GM_N_WIND](0.2617993877991494, 0.2617993877991494, 0.2617993877991494, 0.17453292519943295, 0.17453292519943295, 0.4363323129985824);
const float GM_WIND_B_K[GM_N_WIND] = float[GM_N_WIND](0.4014257279586958, 0.4188790204786391, 0.6981317007977318, 0.3141592653589793, 0.3141592653589793, 0.15707963267948966);
const float GM_WIND_LN_RK[GM_N_WIND] = float[GM_N_WIND](8.502458915478245, 8.70958898561854, 9.093859769993305, 8.406333739703788, 8.406333739703788, 9.022609561204703);
const float GM_WIND_T_LO[GM_N_WIND] = float[GM_N_WIND](0.25118263847885025, 0.3076401696598983, 0.18173080006571574, -0.017455064928217585, -0.017455064928217585, 0.20163536937154192);
const float GM_WIND_T_HI[GM_N_WIND] = float[GM_N_WIND](0.21438142424973086, 0.017455064928217585, 0.15302150298122655, 0.354118572530698, 0.354118572530698, 0.20163536937154192);
const float GM_WIND_B_LO2[GM_N_WIND] = float[GM_N_WIND](-174.53292519943295, -174.53292519943295, -174.53292519943295, 0.08726646259971647, 0.08726646259971647, -174.53292519943295);
const float GM_WIND_DT_LO2[GM_N_WIND] = float[GM_N_WIND](0.0, 0.0, 0.0, 0.18479767400963715, 0.18479767400963715, 0.0);
const float GM_WIND_B_LO3[GM_N_WIND] = float[GM_N_WIND](-174.53292519943295, -174.53292519943295, -174.53292519943295, -5.969026041820607, -5.969026041820607, -174.53292519943295);
const float GM_WIND_DT_LO3[GM_N_WIND] = float[GM_N_WIND](0.0, 0.0, 0.0, -0.11493482979837835, -0.11493482979837835, 0.0);
const float GM_WIND_B_HI2[GM_N_WIND] = float[GM_N_WIND](174.53292519943295, 1.6929693744344996, 2.007128639793479, 174.53292519943295, 174.53292519943295, 174.53292519943295);
const float GM_WIND_DT_HI2[GM_N_WIND] = float[GM_N_WIND](0.0, 0.13199593642091023, 0.07784668814433657, 0.0, 0.0, 0.0);
const float GM_WIND_PH[GM_N_WIND] = float[GM_N_WIND](0.0, 1.7, 3.1, 4.6, 4.6, 5.9);
const float GM_WIND_OFS[GM_N_WIND] = float[GM_N_WIND](0.0, 0.0, 0.0, 0.0, -6.283185307179586, 0.0);
const vec4 GM_WIND_W[GM_N_WIND] = vec4[GM_N_WIND](vec4(1.0, 1.0, 1.0, 1.0), vec4(1.0, 0.6, 0.25, 0.7), vec4(1.0, 1.0, 1.0, 1.0), vec4(0.8, 0.5, 0.25, 1.0), vec4(0.8, 0.5, 0.25, 1.0), vec4(0.5, 0.2, 0.0, 0.3));
const int GM_ARM_MEAN_N = 64;
const vec4 GM_ARM_MEAN[GM_ARM_MEAN_N] = vec4[GM_ARM_MEAN_N](vec4(0.0, 0.0, 0.0, 0.0), vec4(0.0, 0.0, 0.0, 0.0), vec4(0.0, 0.0, 0.0, 0.0), vec4(9.005174734233428e-21, 4.527768463414435e-12, 1.427541714520627e-7, 5.07808365095065e-18), vec4(3.5718171178136416e-20, 1.3449856533409901e-11, 3.679019381810974e-7, 2.386700894099496e-17), vec4(2.2885232428393132e-17, 4.5668344849087027e-10, 2.4897110024477585e-6, 2.1547903631530432e-14), vec4(9.164677475964448e-12, 4.611550276755766e-7, 0.00010171389060800007, 4.778162739003388e-9), vec4(7.322958915690711e-7, 0.00018615850749736294, 0.002761323446801713, 8.152283555067299e-5), vec4(0.0007503721007087504, 0.007267040318053175, 0.023093165252039777, 0.014270874297816333), vec4(0.021235051795088066, 0.04387489847926986, 0.07925422744979635, 0.08277588722519723), vec4(0.09162615084584656, 0.13240054790209144, 0.17882138222097838, 0.14899698263564196), vec4(0.21253803952863845, 0.2639522315577677, 0.2682266059451978, 0.3223824173601488), vec4(0.1742864553997098, 0.29196907702378594, 0.30753545252988956, 0.3393095185167521), vec4(0.35036283223622616, 0.39610326707603266, 0.37892979037655516, 0.39203946638574055), vec4(0.41124512650637124, 0.4449999382723361, 0.4407295537033994, 0.42188091887010415), vec4(0.29321006362882995, 0.35836090970397066, 0.42717236926865554, 0.34441526876445466), vec4(0.16270747558206797, 0.2608400151986703, 0.38188932839750395, 0.2995719852525829), vec4(0.1643954023838344, 0.2530915387768942, 0.3598510269790787, 0.27940726879328587), vec4(0.19386372197194146, 0.2675212777630551, 0.36433225843456996, 0.23956633180630021), vec4(0.2556047669825993, 0.3088223626865408, 0.39791090533934637, 0.29642613775837273), vec4(0.3842259602647931, 0.37448099046094924, 0.4320554729316238, 0.36852707398010043), vec4(0.3562963081938264, 0.35960068536215867, 0.424183991087496, 0.2946692081925483), vec4(0.2605450643916752, 0.3060000761701844, 0.39486881996540707, 0.2855306259171123), vec4(0.24085036081386443, 0.3106700992506655, 0.3863984628153124, 0.3591077126606445), vec4(0.2782305207352222, 0.3444272200734785, 0.39355598087788823, 0.401774428755657), vec4(0.24512906703883597, 0.3338587293987058, 0.3911098425394548, 0.33681800779990456), vec4(0.16653777831449654, 0.2888689931520994, 0.37750066307309615, 0.2926504263185715), vec4(0.13952777115729006, 0.25727773538070736, 0.3687670279265767, 0.27401049218768014), vec4(0.14993293672099542, 0.2567121090853414, 0.3745577649837736, 0.26330931281099434), vec4(0.18512274263776904, 0.2815686392035199, 0.3881127771724891, 0.27915147592919975), vec4(0.23252575804122502, 0.30280941866978306, 0.3926520038705167, 0.2726105342825367), vec4(0.23451583634557055, 0.2922504363314361, 0.3761949392203016, 0.23472754291693596), vec4(0.20857423283719426, 0.2556255154122642, 0.33968039518511894, 0.2073906350976421), vec4(0.17613329434815758, 0.20901186041758518, 0.2919088326613381, 0.15655441597511632), vec4(0.11959054703802235, 0.15903606566866318, 0.24109212337000613, 0.09846203506218819), vec4(0.06817329280758554, 0.1122967511286078, 0.19184120425716783, 0.05670374636357493), vec4(0.03702319833125005, 0.07424470182702883, 0.14644161226905067, 0.02885337274424105), vec4(0.01967687150131317, 0.04575628427915902, 0.10647246386550699, 0.013519552748216297), vec4(0.01053042163837115, 0.02598079843861608, 0.07326988825869915, 0.006576841904007953), vec4(0.005701275304639956, 0.013594516673188138, 0.047577144527962904, 0.003203980416791513), vec4(0.00293732296370808, 0.006631306156044641, 0.029172940057124654, 0.0014129388590087629), vec4(0.0013649155538198988, 0.0030479509303490615, 0.016953735657925545, 0.0005649978462935623), vec4(0.0005736770526307697, 0.0013232282224673825, 0.009385151375427333, 0.00022807526038819283), vec4(0.00023302728030445954, 0.0005401851863449413, 0.004973566099739303, 0.00010695838529112006), vec4(0.00010382171849735712, 0.0002060390169032047, 0.002533495782274468, 6.19384464503815e-5), vec4(5.4693415627802675e-5, 7.305461932608085e-5, 0.0012442636158288764, 4.15004637203736e-5), vec4(3.2463707046117195e-5, 2.400977499248086e-5, 0.0005904696831907436, 2.9691358244370567e-5), vec4(2.0538933952996482e-5, 7.3072655294387005e-6, 0.00027121388898178014, 2.1073560528939612e-5), vec4(1.3864623458400423e-5, 2.060312260408289e-6, 0.00012074919929421337, 1.3986507374077918e-5), vec4(9.761328389404579e-6, 5.389021031247548e-7, 5.217869892947572e-5, 9.674588694394237e-6), vec4(7.119997715768817e-6, 1.310182611681189e-7, 2.1912241084468767e-5, 7.290768757621156e-6), vec4(5.54204386549669e-6, 2.967605104855487e-8, 8.953332973884837e-6, 5.727967093452721e-6), vec4(4.677841176365615e-6, 6.278185573586221e-9, 3.563508773040037e-6, 4.375283368448616e-6), vec4(4.062021650302538e-6, 1.2438466690390445e-9, 1.3830200163174967e-6, 3.2547626807055732e-6), vec4(3.3777678521686006e-6, 2.314059029537066e-10, 5.239302362690423e-7, 2.4998686601311468e-6), vec4(2.691324538375958e-6, 4.053462173059901e-11, 1.9392243763038397e-7, 1.9470290184608746e-6), vec4(2.1379240712467387e-6, 6.703110518194779e-12, 7.019237300283678e-8, 1.5269841761480223e-6), vec4(1.7378585875735613e-6, 1.0491935694971221e-12, 2.486809669481423e-8, 1.2004237390498415e-6), vec4(1.4279683575181568e-6, 1.5583465225592352e-13, 8.63093472001083e-9, 9.485105290855729e-7), vec4(1.1512015212350224e-6, 2.2017477440808655e-14, 2.9369587432874986e-9, 7.49989414774302e-7), vec4(8.961451971306085e-7, 2.966165461437259e-15, 9.806542093705785e-10, 5.819079449165888e-7), vec4(6.777363710538053e-7, 3.818902106525785e-16, 3.215563527606008e-10, 4.4164998601356946e-7), vec4(5.065511392327775e-7, 4.7092240574437537e-17, 1.036235711725976e-10, 3.306989728561932e-7), vec4(3.797630834120559e-7, 5.5736730614948845e-18, 3.2843496830284067e-11, 2.472344498118595e-7));

// Cópias não-const das tabelas acima, que são as indexadas em tempo de execução. Um array `const`
// indexado dinamicamente vira, no SPIR-V, uma cópia local inicializada a cada uso; o MoltenVK
// (SPIRV-Cross → Metal) a materializa em memória de thread a cada passo do raio (dezenas de vezes
// mais lento). Uma variável global inicializada e nunca escrita vira um array em `constant`.
float GM_WIND_B_MIN_T[GM_N_WIND] = GM_WIND_B_MIN;
float GM_WIND_B_MAX_T[GM_N_WIND] = GM_WIND_B_MAX;
float GM_WIND_TAU_OUT_T[GM_N_WIND] = GM_WIND_TAU_OUT;
float GM_WIND_TAU_IN_T[GM_N_WIND] = GM_WIND_TAU_IN;
float GM_WIND_B_K_T[GM_N_WIND] = GM_WIND_B_K;
float GM_WIND_LN_RK_T[GM_N_WIND] = GM_WIND_LN_RK;
float GM_WIND_T_LO_T[GM_N_WIND] = GM_WIND_T_LO;
float GM_WIND_T_HI_T[GM_N_WIND] = GM_WIND_T_HI;
float GM_WIND_B_LO2_T[GM_N_WIND] = GM_WIND_B_LO2;
float GM_WIND_DT_LO2_T[GM_N_WIND] = GM_WIND_DT_LO2;
float GM_WIND_B_LO3_T[GM_N_WIND] = GM_WIND_B_LO3;
float GM_WIND_DT_LO3_T[GM_N_WIND] = GM_WIND_DT_LO3;
float GM_WIND_B_HI2_T[GM_N_WIND] = GM_WIND_B_HI2;
float GM_WIND_DT_HI2_T[GM_N_WIND] = GM_WIND_DT_HI2;
float GM_WIND_PH_T[GM_N_WIND] = GM_WIND_PH;
float GM_WIND_OFS_T[GM_N_WIND] = GM_WIND_OFS;
vec4 GM_WIND_W_T[GM_N_WIND] = GM_WIND_W;
vec4 GM_ARM_MEAN_T[GM_ARM_MEAN_N] = GM_ARM_MEAN;

const float GM_BULGE_X0 = 1500.0;
const float GM_BULGE_Y0 = 600.0;
const float GM_BULGE_Z0 = 420.0;
const float GM_BAR_COS = 0.8910065241883679;
const float GM_BAR_SIN = -0.4539904997395468;

const float GM_HALO_Q = 0.65;
const float GM_HALO_RC = 1000.0;

const float GM_DUST_RD = 3000.0;
const float GM_DUST_HZ = 100.0;
const float GM_DUST_R_FLARE = 8000.0;
const float GM_DUST_HOLE = 0.6;
const float GM_DUST_R_HOLE = 3000.0;
const float GM_DUST_NUC_AV = 0.16;
const float GM_DUST_NUC_R = 250.0;
const float GM_DUST_ARM_AMP = 0.2;
// Ruído da poeira (ver dust_noise em model.rs): fBm de ruído de gradiente+valor sobre hash inteiro,
// não periódico, num domínio cisalhado em espiral.
const int GM_DUST_NOISE_OCT = 3;
const float GM_DUST_NOISE_SCALE = 0.0033333333333333335;
const float GM_DUST_NOISE_ZSTRETCH = 2.5;
const float GM_DUST_NOISE_LACUN = 2.07;
const float GM_DUST_NOISE_GAIN = 0.55;
const float GM_DUST_NOISE_VAL = 0.6;
const float GM_DUST_NOISE_WIND = 1.0;
const float GM_DUST_NOISE_WIND_R = 1500.0;
const float GM_DUST_NOISE_ROT_0 = 0.5208747514910537;
const float GM_DUST_NOISE_ROT_1 = -0.7037773359840954;
const float GM_DUST_NOISE_ROT_2 = -0.4831013916500994;
const float GM_DUST_NOISE_ROT_3 = 0.16580516898608355;
const float GM_DUST_NOISE_ROT_4 = 0.6385685884691849;
const float GM_DUST_NOISE_ROT_5 = -0.7514910536779325;
const float GM_DUST_NOISE_ROT_6 = 0.8373757455268389;
const float GM_DUST_NOISE_ROT_7 = 0.3113320079522863;
const float GM_DUST_NOISE_ROT_8 = 0.4493041749502983;
const float GM_DUST_NOISE_OFS_0 = 37.21;
const float GM_DUST_NOISE_OFS_1 = -11.73;
const float GM_DUST_NOISE_OFS_2 = 23.57;
const float GM_DUST_NOISE_AMP = 2.755;
const float GM_DUST_NOISE_S = 0.85;
const float GM_DUST_NOISE_NORM = 1.43;

// Normalizações derivadas (Model::new em model.rs): densidade no plano em R0 (média azimutal) de
// cada população de disco, densidade central do bojo, coeficiente do halo, A_V/pc da poeira em R0.
const float GM_N_DISK_0 = 3.218876794372493e-3;
const float GM_N_DISK_1 = 3.5114158052084565e-2;
const float GM_N_DISK_2 = 7.145909119759228e-2;
const float GM_N_DISK_3 = 1.0233802421460837e-2;
const float GM_N_BULGE = 4.09992256660353;
const float GM_N_HALO = 2.796337259331317e8;
const float GM_DUST_A0 = 1.0003556561976059e-3;

const float GM_PI = 3.14159265358979;

// Nuvens escuras próximas (model.rs: DUST_CLOUDS / CloudW): centro C (mundo, pc), eixo longo A e
// linha de visada V unitários, k = 1/(2σ²) longo, curto e de profundidade, amplitude (A_V/pc).
const float GM_CLOUD_0_CX = -7.979905318017982e3;
const float GM_CLOUD_0_CY = 1.1437001796735142e2;
const float GM_CLOUD_0_CZ = 4.48415465515603e1;
const float GM_CLOUD_0_AX = -5.063923272218335e-1;
const float GM_CLOUD_0_AY = 8.229893252133239e-1;
const float GM_CLOUD_0_AZ = 2.5740120729276555e-1;
const float GM_CLOUD_0_VX = 8.612812260087742e-1;
const float GM_CLOUD_0_VY = 4.972609476841366e-1;
const float GM_CLOUD_0_VZ = 1.0452846326765347e-1;
const float GM_CLOUD_0_KD = 4.0816326530612246e-4;
const float GM_CLOUD_0_KL = 4.0816326530612246e-4;
const float GM_CLOUD_0_KS = 6.172839506172839e-3;
const float GM_CLOUD_0_AMP = 4.3313733300726985e-2;
const float GM_CLOUD_1_CX = -7.985171388508885e3;
const float GM_CLOUD_1_CY = 6.724732848999025e2;
const float GM_CLOUD_1_CZ = 4.522964769175068e1;
const float GM_CLOUD_1_AX = -9.612616959383189e-1;
const float GM_CLOUD_1_AY = 2.7563735581699916e-1;
const float GM_CLOUD_1_AZ = 0.0;
const float GM_CLOUD_1_VX = 2.754694449873076e-1;
const float GM_CLOUD_1_VY = 9.606761212855751e-1;
const float GM_CLOUD_1_VZ = 3.489949670250097e-2;
const float GM_CLOUD_1_KD = 5e-5;
const float GM_CLOUD_1_KL = 5e-5;
const float GM_CLOUD_1_KS = 1.0330578512396695e-3;
const float GM_CLOUD_1_AMP = 5.1862496452186255e-3;
const float GM_CLOUD_2_CX = -8.040475330653124e3;
const float GM_CLOUD_2_CY = -6.004456736865996e0;
const float GM_CLOUD_2_CZ = 4.6312973568900645e1;
const float GM_CLOUD_2_AX = 1.741555758569339e-1;
const float GM_CLOUD_2_AY = 5.66519077457299e-1;
const float GM_CLOUD_2_AZ = -8.054352675881971e-1;
const float GM_CLOUD_2_VX = 9.823190667634029e-1;
const float GM_CLOUD_2_VY = -4.288897669189997e-2;
const float GM_CLOUD_2_VZ = 1.8223552549214747e-1;
const float GM_CLOUD_2_KD = 2.2222222222222222e-3;
const float GM_CLOUD_2_KL = 3.472222222222222e-3;
const float GM_CLOUD_2_KS = 2.4691358024691357e-2;
const float GM_CLOUD_2_AMP = 1.7287498817395416e-1;
const float GM_CLOUD_3_CX = -8.085307266219012e3;
const float GM_CLOUD_3_CY = -1.542666149946778e2;
const float GM_CLOUD_3_CZ = 1.765856684128897e1;
const float GM_CLOUD_3_AX = 8.571673007021123e-1;
const float GM_CLOUD_3_AY = 5.150380749100542e-1;
const float GM_CLOUD_3_AZ = 0.0;
const float GM_CLOUD_3_VX = 5.149596321166025e-1;
const float GM_CLOUD_3_VY = -8.570367499704323e-1;
const float GM_CLOUD_3_VZ = -1.745240643728351e-2;
const float GM_CLOUD_3_KD = 2.2222222222222222e-3;
const float GM_CLOUD_3_KL = 7.8125e-3;
const float GM_CLOUD_3_KS = 1.3888888888888888e-2;
const float GM_CLOUD_3_AMP = 1.5957691216057307e-1;

// Perfis somados dos braços em (x, y), r = |xy| (Model::spiral): (jovem, intermediária, velha,
// poeira), sem normalizar. Por volta: posição ln R_braço(β) por trechos + ondulação, distância
// d = R·(ln R − ln R_braço), gaussianas σ, √2σ, 2σ (uma exp e quadrados), faixa de poeira na borda
// interna, penas na borda externa, falhas e modulação ao longo do braço, rampas nas pontas.
// Custo por chamada: GM_N_WIND = 6 voltas × (~3 exp + 10 sin/cos + ~60 ALU) + 1 atan + 1 log —
// ~90 transcendentais. É a parte mais cara do modelo: gm_unresolved_radiance a avalia uma vez por
// passo para estrelas e poeira juntas.
vec4 gm_arm_terms(vec2 xy, float r) {
    const float TAU = 6.283185307179586;
    float rr = max(r, 1.0);
    float lnr = log(rr);
    float beta0 = GM_PI - atan(xy.y, xy.x);
    float sig0 = max(336.0 + 0.036 * (rr - 8150.0), 120.0);
    vec4 s = vec4(0.0);
    for (int k = 0; k < GM_N_WIND; k++) {
        float lo = GM_WIND_B_MAX_T[k] - TAU;
        float b = lo + mod(beta0 - lo, TAU) + GM_WIND_OFS_T[k];
        float taper = smoothstep(GM_WIND_B_MIN_T[k], GM_WIND_B_MIN_T[k] + GM_WIND_TAU_OUT_T[k], b)
            * (1.0 - smoothstep(GM_WIND_B_MAX_T[k] - GM_WIND_TAU_IN_T[k], GM_WIND_B_MAX_T[k], b));
        float ph = GM_WIND_PH_T[k];
        float db = b - GM_WIND_B_K_T[k];
        float ln_arm = GM_WIND_LN_RK_T[k] - GM_WIND_T_LO_T[k] * min(db, 0.0) - GM_WIND_T_HI_T[k] * max(db, 0.0)
            - GM_WIND_DT_LO2_T[k] * min(b - GM_WIND_B_LO2_T[k], 0.0) - GM_WIND_DT_LO3_T[k] * min(b - GM_WIND_B_LO3_T[k], 0.0)
            - GM_WIND_DT_HI2_T[k] * max(b - GM_WIND_B_HI2_T[k], 0.0)
            + GM_ARM_WOB_0 * sin(2.3 * b + ph) + GM_ARM_WOB_1 * sin(5.9 * b + 1.7 * ph);
        float u = lnr - ln_arm;
        float d = rr * u;
        float sig = sig0 * (1.0 + GM_ARM_WIDTH_VAR * sin(3.7 * b + 2.3 * ph));
        float x2 = d * d / (2.0 * sig * sig);
        float e_old = exp(-0.25 * x2);
        float e_mid = e_old * e_old;
        float e_y = e_mid * e_mid;
        float amod = 1.0 + GM_ARM_MOD_0 * sin(1.9 * b + 0.7 * ph) + GM_ARM_MOD_1 * sin(4.7 * b + 3.1 * ph);
        float gap = smoothstep(-0.95, -0.5, sin(2.7 * b + 1.3 * ph));
        float chi = GM_FEATHER_K * (b + u / GM_FEATHER_DT) + 1.5 * sin(13.0 * b + ph);
        float c = 0.5 + 0.5 * cos(chi);
        float c2 = c * c;
        float c4 = c2 * c2;
        float fea = c4 * c4 * smoothstep(-0.3, 0.7, sin(0.21 * chi + 2.0 * ph)) * smoothstep(0.4 * sig, sig, d)
            * exp(-max(d, 0.0) / (GM_FEATHER_REACH * sig));
        float tl = (d + GM_DUST_LANE_OFS * sig) / (GM_DUST_LANE_W * sig);
        float ed = exp(-0.5 * tl * tl);
        vec4 w = GM_WIND_W_T[k];
        s += taper * vec4(amod * gap * w.x * (e_y + GM_FEATHER_AMP * fea),
                          amod * (0.5 + 0.5 * gap) * w.y * e_mid,
                          w.z * e_old,
                          amod * w.w * (ed + 0.6 * GM_FEATHER_AMP * fea));
    }
    return s * smoothstep(GM_ARM_R_CUT_0, GM_ARM_R_CUT_1, r);
}

// Média azimutal dos perfis no anel de raio r (Model::arm_mean_at): interpolação linear na tabela.
vec4 gm_arm_mean(float r) {
    float u = min(r * (1.0 / GM_ARM_MEAN_DR), float(GM_ARM_MEAN_N - 1) - 1e-3);
    int i = int(u);
    return mix(GM_ARM_MEAN_T[i], GM_ARM_MEAN_T[i + 1], u - float(i));
}

// gm_disk_surface com os braços já avaliados (sp = gm_arm_terms, sm = gm_arm_mean em r).
vec4 gm_disk_surface_arms(vec2 xy, float r, vec4 sp, vec4 sm) {
    float r2 = dot(xy, xy);
    float er = exp(-(r - GM_R0) / GM_THIN_RD);
    float hole = exp(-r2 / (GM_R_HOLE * GM_R_HOLE));
    // barra longa: cos¹⁶(φ − φ_b) sem atan
    float cb = (xy.x * GM_BAR_COS + xy.y * GM_BAR_SIN) / max(r, 1.0);
    float c2 = cb * cb;
    float c4 = c2 * c2;
    float c8 = c4 * c4;
    float bar = smoothstep(GM_LONG_BAR_R_0, GM_LONG_BAR_R_1, r) * (1.0 - smoothstep(GM_LONG_BAR_R_2, GM_LONG_BAR_R_3, r))
        * (c8 * c8 * GM_LONG_BAR_INV_MEAN - 1.0);
    vec3 amp = vec3(GM_ARM_AMP_0, GM_ARM_AMP_1, GM_ARM_AMP_2);
    vec3 dpl = vec3(GM_ARM_DEPLETE_0, GM_ARM_DEPLETE_1, GM_ARM_DEPLETE_2);
    vec3 den = max(sm.xyz, vec3(GM_ARM_FLOOR_0, GM_ARM_FLOOR_1, GM_ARM_FLOOR_2));
    vec3 dep = dpl + (vec3(1.0) - dpl) * sm.xyz / den;
    vec3 f = vec3(1.0) - amp * dep + amp * sp.xyz / den;
    vec3 thin = vec3(GM_N_DISK_0, GM_N_DISK_1, GM_N_DISK_2) * er
        * (vec3(1.0) - vec3(GM_THIN_HOLE_0, GM_THIN_HOLE_1, GM_THIN_HOLE_2) * hole) * f
        * (vec3(1.0) + vec3(GM_LONG_BAR_AMP_0, GM_LONG_BAR_AMP_1, GM_LONG_BAR_AMP_2) * bar);
    float thick = GM_N_DISK_3 * exp(-(r - GM_R0) / GM_THICK_RD);
    return vec4(thin, thick);
}

// Densidade no plano z = 0 das 4 populações de disco em (x, y).
vec4 gm_disk_surface(vec2 xy) {
    float r = length(xy);
    return gm_disk_surface_arms(xy, r, gm_arm_terms(xy, r), gm_arm_mean(r));
}

// Densidade das 4 populações de disco (fino jovem, intermediário, velho, espesso).
vec4 gm_density_disk(vec3 p) {
    float z = abs(p.z);
    return gm_disk_surface(p.xy)
        * exp(-z * vec4(1.0 / GM_DISK_HZ_0, 1.0 / GM_DISK_HZ_1, 1.0 / GM_DISK_HZ_2, 1.0 / GM_DISK_HZ_3));
}

// Bojo/barra triaxial (Dwek et al. 1995, G2).
float gm_density_bulge(vec3 p) {
    float xb = p.x * GM_BAR_COS + p.y * GM_BAR_SIN;
    float yb = p.y * GM_BAR_COS - p.x * GM_BAR_SIN;
    float a = xb / GM_BULGE_X0;
    float b = yb / GM_BULGE_Y0;
    float c = p.z / GM_BULGE_Z0;
    float s2 = a * a + b * b;
    float c2 = c * c;
    return GM_N_BULGE * exp(-0.5 * sqrt(s2 * s2 + c2 * c2));
}

// Halo estelar achatado, ρ ∝ (r_q² + r_c²)^(−3/2).
float gm_density_halo(vec3 p) {
    float zq = p.z / GM_HALO_Q;
    float m2 = dot(p.xy, p.xy) + zq * zq + GM_HALO_RC * GM_HALO_RC;
    return GM_N_HALO / (m2 * sqrt(m2));
}

// Densidade estelar (estrelas/pc³) de cada população.
void gm_density(vec3 p, out float rho[GM_N_POP]) {
    vec4 d = gm_density_disk(p);
    rho[0] = d.x;
    rho[1] = d.y;
    rho[2] = d.z;
    rho[3] = d.w;
    rho[4] = gm_density_bulge(p);
    rho[5] = gm_density_halo(p);
}

// gm_dust_plane com os braços já avaliados (r2 = |xy|², r = √r2; sd, sm = componente .w de
// gm_arm_terms e de gm_arm_mean em r).
vec2 gm_dust_plane_arms(float r2, float r, float sd, float sm) {
    // faixas de poeira na borda interna dos mesmos braços das estrelas
    float arm = 1.0 + GM_DUST_ARM_AMP * (sd - sm) / max(sm, GM_ARM_FLOOR_3);
    float hole = 1.0 - GM_DUST_HOLE * exp(-r2 / (GM_DUST_R_HOLE * GM_DUST_R_HOLE));
    float disk = GM_DUST_A0 * exp(-(r - GM_R0) / GM_DUST_RD) * hole * arm;
    float nuc = GM_DUST_NUC_AV * exp(-r2 / (GM_DUST_NUC_R * GM_DUST_NUC_R));
    return vec2(disk + nuc, GM_DUST_HZ * exp((r - GM_R0) / GM_DUST_R_FLARE));
}

// Poeira sem o ruído no plano z = 0 (A_V/pc, .x) e escala de altura local com flare (pc, .y):
// a poeira suave em (x, y, z) é .x · exp(−|z|/.y). Avalia os braços (caro: ver gm_arm_terms).
vec2 gm_dust_plane(vec2 xy) {
    float r2 = dot(xy, xy);
    float r = sqrt(r2);
    return gm_dust_plane_arms(r2, r, gm_arm_terms(xy, r).w, gm_arm_mean(r).w);
}

// Uma nuvem: elipsoide gaussiano com eixo longo `ax` no céu e eixo de profundidade `vw` (linha de
// visada do Sol ao centro) (A_V/pc).
float gm_dust_cloud(vec3 p, vec3 c, vec3 ax, vec3 vw, float kl, float ks, float kd, float amp) {
    vec3 d = p - c;
    float t = dot(d, ax);
    float u = dot(d, vw);
    return amp * exp(-(dot(d, d) - t * t - u * u) * ks - t * t * kl - u * u * kd);
}

// Nuvens escuras próximas (A_V/pc, sem o ruído).
float gm_dust_clouds(vec3 p) {
    float s = 0.0;    s += gm_dust_cloud(p, vec3(GM_CLOUD_0_CX, GM_CLOUD_0_CY, GM_CLOUD_0_CZ), vec3(GM_CLOUD_0_AX, GM_CLOUD_0_AY, GM_CLOUD_0_AZ),
                          vec3(GM_CLOUD_0_VX, GM_CLOUD_0_VY, GM_CLOUD_0_VZ), GM_CLOUD_0_KL, GM_CLOUD_0_KS, GM_CLOUD_0_KD, GM_CLOUD_0_AMP);
    s += gm_dust_cloud(p, vec3(GM_CLOUD_1_CX, GM_CLOUD_1_CY, GM_CLOUD_1_CZ), vec3(GM_CLOUD_1_AX, GM_CLOUD_1_AY, GM_CLOUD_1_AZ),
                          vec3(GM_CLOUD_1_VX, GM_CLOUD_1_VY, GM_CLOUD_1_VZ), GM_CLOUD_1_KL, GM_CLOUD_1_KS, GM_CLOUD_1_KD, GM_CLOUD_1_AMP);
    s += gm_dust_cloud(p, vec3(GM_CLOUD_2_CX, GM_CLOUD_2_CY, GM_CLOUD_2_CZ), vec3(GM_CLOUD_2_AX, GM_CLOUD_2_AY, GM_CLOUD_2_AZ),
                          vec3(GM_CLOUD_2_VX, GM_CLOUD_2_VY, GM_CLOUD_2_VZ), GM_CLOUD_2_KL, GM_CLOUD_2_KS, GM_CLOUD_2_KD, GM_CLOUD_2_AMP);
    s += gm_dust_cloud(p, vec3(GM_CLOUD_3_CX, GM_CLOUD_3_CY, GM_CLOUD_3_CZ), vec3(GM_CLOUD_3_AX, GM_CLOUD_3_AY, GM_CLOUD_3_AZ),
                          vec3(GM_CLOUD_3_VX, GM_CLOUD_3_VY, GM_CLOUD_3_VZ), GM_CLOUD_3_KL, GM_CLOUD_3_KS, GM_CLOUD_3_KD, GM_CLOUD_3_AMP);
    return s;
}

// Poeira sem o ruído (A_V/pc): disco + nuvens.
float gm_dust_smooth(vec3 p) {
    vec2 d = gm_dust_plane(p.xy);
    return d.x * exp(-abs(p.z) / d.y) + gm_dust_clouds(p);
}

// Hash de um vértice da grade do ruído, já com os produtos por eixo (hx = uint(ix)·0x8da6b343 etc.):
// finalizador "lowbias32". Mesmos bits que noise_hash em model.rs (aritmética de uint com estouro).
uint gm_noise_mix(uint h) {
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

// Contribuição de um vértice: VAL·valor + gradiente·(posição relativa ao vértice).
float gm_noise_corner(uint h, vec3 d) {
    h = gm_noise_mix(h);
    vec3 g = vec3(uvec3(h, h >> 10u, h >> 20u) & uvec3(1023u)) * (2.0 / 1023.0) - 1.0;
    float val = float((h * 0x9e3779b1u) >> 8u) * (2.0 / 16777215.0) - 1.0;
    return GM_DUST_NOISE_VAL * val + dot(g, d);
}

// Uma oitava de ruído de gradiente+valor (grad_value_noise em model.rs), interpolação quíntica.
float gm_grad_value_noise(vec3 q) {
    vec3 fl = floor(q);
    vec3 f = q - fl;
    const uvec3 K = uvec3(0x8da6b343u, 0xd8163841u, 0xcb1ab31fu);
    uvec3 h0 = uvec3(ivec3(fl)) * K;   // produtos por eixo nos vértices 0 e 1
    uvec3 h1 = h0 + K;
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec3 g = f - 1.0;
    float c000 = gm_noise_corner(h0.x ^ h0.y ^ h0.z, f);
    float c100 = gm_noise_corner(h1.x ^ h0.y ^ h0.z, vec3(g.x, f.y, f.z));
    float c010 = gm_noise_corner(h0.x ^ h1.y ^ h0.z, vec3(f.x, g.y, f.z));
    float c110 = gm_noise_corner(h1.x ^ h1.y ^ h0.z, vec3(g.x, g.y, f.z));
    float c001 = gm_noise_corner(h0.x ^ h0.y ^ h1.z, vec3(f.x, f.y, g.z));
    float c101 = gm_noise_corner(h1.x ^ h0.y ^ h1.z, vec3(g.x, f.y, g.z));
    float c011 = gm_noise_corner(h0.x ^ h1.y ^ h1.z, vec3(f.x, g.y, g.z));
    float c111 = gm_noise_corner(h1.x ^ h1.y ^ h1.z, g);
    vec4 x = mix(vec4(c000, c010, c001, c011), vec4(c100, c110, c101, c111), u.x);
    vec2 y = mix(x.xz, x.yw, u.y);
    return mix(y.x, y.y, u.z);
}

// Ruído determinístico da poeira, ~N(0, 1): fBm não periódico de GM_DUST_NOISE_OCT oitavas
// (rotação 3D e deslocamento entre oitavas) no domínio cisalhado em espiral — o domínio gira de
// −WIND·ln(max(R, WIND_R)/R0) em torno de z, o que estica cada estrutura ao longo de uma espiral
// de pitch ~45° (penas/esporões de poeira).
// Custo: por oitava 8 hashes inteiros (~9 ops cada) + 8 gradientes/valores (~12) + interpolação
// (~30) ≈ 250 ops escalares, quase tudo ALU inteira/FMA (sem transcendentais); ~750 por chamada (3 oitavas)
// mais log+sin+cos do cisalhamento. O giroide anterior custava ~24 sin/cos + ~100 ALU. No laço
// da luz não resolvida só é avaliado nos passos com poeira apreciável (dav > 1e-5 mag).
float gm_dust_noise(vec3 p) {
    float r = length(p.xy);
    float th = -GM_DUST_NOISE_WIND * log(max(r, GM_DUST_NOISE_WIND_R) * (1.0 / GM_R0));
    float s = sin(th);
    float c = cos(th);
    vec3 q = vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z * GM_DUST_NOISE_ZSTRETCH) * GM_DUST_NOISE_SCALE;
    const mat3 rot = mat3(GM_DUST_NOISE_ROT_0, GM_DUST_NOISE_ROT_3, GM_DUST_NOISE_ROT_6,    // colunas
                          GM_DUST_NOISE_ROT_1, GM_DUST_NOISE_ROT_4, GM_DUST_NOISE_ROT_7,
                          GM_DUST_NOISE_ROT_2, GM_DUST_NOISE_ROT_5, GM_DUST_NOISE_ROT_8);
    const vec3 ofs = vec3(GM_DUST_NOISE_OFS_0, GM_DUST_NOISE_OFS_1, GM_DUST_NOISE_OFS_2);
    float n = 0.0;
    float amp = 1.0;
    for (int i = 0; i < GM_DUST_NOISE_OCT; i++) {
        n += amp * gm_grad_value_noise(q);
        q = (rot * q) * GM_DUST_NOISE_LACUN + ofs;
        amp *= GM_DUST_NOISE_GAIN;
    }
    return n * GM_DUST_NOISE_AMP;
}

// Extinção diferencial na banda V (mag/pc).
float gm_dust_av_per_pc(vec3 p) {
    float s = gm_dust_smooth(p);
    if (s < 1e-12) {
        return s;
    }
    return s * exp(GM_DUST_NOISE_S * gm_dust_noise(p)) * (1.0 / GM_DUST_NOISE_NORM);
}

// ---------------------------------------------------------------------------------------------
// LUZ NÃO RESOLVIDA — espelho de crates/sv-galaxy/src/unresolved.rs
// (`Galaxy::unresolved_radiance_fast` é a transliteração em f64 deste laço; a referência
// convergida é `Galaxy::unresolved_radiance`.)
//
// Regra de corte: uma estrela é desenhada individualmente se e só se V aparente (com extinção,
// se a poeira estiver ligada) ≤ m_lim; o resto é integrado aqui:
//   I_c = 1/(4π) ∫ ds Σ_pop ρ_pop(x) · Λ_pop,c(M_corte(s)) · T_c(s)        [L☉V · pc⁻² · sr⁻¹]
//   M_corte(s) = m_lim − 5·log10(s/10) − A_V(s),   T_c(s) = 10^(−0.4·k_c·A_V(s))
// Energia do pixel = I · exposure_scale(m_white) · ângulo sólido do pixel.
//
// Textura `faint` (Galaxy::faint_rgb_table): largura GM_FAINT_N (colunas de M_V, passo
// GM_FAINT_MV_STEP a partir de GM_FAINT_MV_MIN), altura GM_N_POP (uma linha por população),
// RGBA float, filtro LINEAR, CLAMP_TO_EDGE. rgb = luminosidade por estrela (já colorida, sRGB
// linear) das estrelas mais fracas que o M_V da coluna; a = a mesma em V. A coluna 0 tem toda a
// luz e a última vale 0, então o CLAMP_TO_EDGE resolve as duas pontas.
// ---------------------------------------------------------------------------------------------

// Razões de extinção por canal sRGB linear, k_c = A_c/A_V: lei CCM89 com R_V = 3.1 nos
// comprimentos de onda dominantes dos primários sRGB (611.4, 549.1 e 464.3 nm).
const float GM_EXT_K_R = 0.8880589904987176;
const float GM_EXT_K_G = 1.0007357031449746;
const float GM_EXT_K_B = 1.2368363516881733;

const float GM_FAINT_MV_MIN = -12.0;
const float GM_FAINT_MV_STEP = 0.125;
const float GM_FAINT_N = 297.0;
// Meia aresta do cubo raiz: as estrelas (e a poeira contada aqui) só existem dentro dele.
const float GM_ROOT_HALF = 32768.0;
// Passo adaptativo (k = step_scale):
//   ds = k · min(EPS_S·max(s + S0, |z| − Z1), EPS_Z·(|z| + H0)/|rd.z|, EPS_C·(|x| + RC0))
// 1º termo: passos log-espaçados a partir da câmera (a tabela é função de log s; vistas de dentro,
// as estruturas têm escala ∝ distância; solto quando a câmera está no halo, |z| > Z1). 2º: afina
// ao chegar ao plano do disco (quem vem de fora cruza o disco com passos de ~100 pc, não ~1 kpc).
// 3º: afina junto ao centro galáctico (bojo, escala de ~400 pc).
const float GM_RAY_S0 = 24.0;
const float GM_RAY_H0 = 150.0;
const float GM_RAY_RC0 = 400.0;
const float GM_RAY_Z1 = 3000.0;
const float GM_RAY_EPS_S = 0.12;
const float GM_RAY_EPS_Z = 0.5;
const float GM_RAY_EPS_C = 0.25;

// Média de exp(−|z|/h) no segmento z_a→z_b, dados e_a = exp(−|z_a|/h) e e_b = exp(−|z_b|/h):
// exata, inclusive quando o segmento cruza o plano. É o que permite atravessar um disco de 65 pc
// de escala com passos de 1 kpc sem erro nem aliasing. Sem ramificações (só seleções).
vec4 gm_zavg(float za, float zb, vec4 ea, vec4 eb, vec4 h) {
    float dz = abs(zb - za);
    vec4 num = (za * zb < 0.0) ? (vec4(2.0) - ea - eb) : abs(ea - eb);
    vec4 exact = h * num / max(dz, 1e-20);
    // segmento quase horizontal: a média dos extremos evita o cancelamento em f32
    return mix(0.5 * (ea + eb), exact, greaterThan(vec4(dz), 0.02 * h));
}

float gm_zavg1(float za, float zb, float ea, float eb, float h) {
    float dz = abs(zb - za);
    float num = (za * zb < 0.0) ? (2.0 - ea - eb) : abs(ea - eb);
    return (dz > 0.02 * h) ? h * num / dz : 0.5 * (ea + eb);
}

// Radiância não resolvida (sRGB linear) ao longo do raio ro + s·rd (rd unitário).
//   m_lim      : magnitude limite das estrelas desenhadas (muito negativo = toda a luz)
//   dust       : liga a extinção (corte pela magnitude extinta + atenuação por canal)
//   step_scale : escala do passo adaptativo (1 = padrão, ~65 passos de dentro da galáxia e ~30 de
//                fora; 0.5 = o dobro de passos). Erro × passos: ver o relatório do crate.
//   max_steps  : teto de iterações. Se não bastar, os passos que restam crescem na razão
//                geométrica que chega exatamente ao fim do raio (não se perde luz; o erro cresce
//                com suavidade em vez de um último passo gigante com uma amostra só)
//   jitter     : posição do ponto de amostragem dentro do passo, em [0, 1); 0.5 = ponto médio.
//                Um valor por pixel/quadro (ruído azul) troca o erro sistemático por ruído.
vec3 gm_unresolved_radiance(vec3 ro, vec3 rd, float m_lim, bool dust, sampler2D faint, float step_scale, int max_steps, float jitter) {
    // recorte ao cubo raiz
    vec3 inv = 1.0 / mix(rd, vec3(1e-20), lessThan(abs(rd), vec3(1e-20)));
    vec3 t0 = (vec3(-GM_ROOT_HALF) - ro) * inv;
    vec3 t1 = (vec3(GM_ROOT_HALF) - ro) * inv;
    vec3 tn = min(t0, t1);
    vec3 tf = max(t0, t1);
    float s = max(max(tn.x, tn.y), max(tn.z, 0.0));
    float s_out = min(min(tf.x, tf.y), tf.z);
    if (s_out <= s) {
        return vec3(0.0);
    }
    const vec4 inv_hz = vec4(1.0 / GM_DISK_HZ_0, 1.0 / GM_DISK_HZ_1, 1.0 / GM_DISK_HZ_2, 1.0 / GM_DISK_HZ_3);
    const vec4 hz = vec4(GM_DISK_HZ_0, GM_DISK_HZ_1, GM_DISK_HZ_2, GM_DISK_HZ_3);
    const vec3 ext_k = vec3(GM_EXT_K_R, GM_EXT_K_G, GM_EXT_K_B) * 0.921034037;  // mag → τ
    float eps_s = GM_RAY_EPS_S * step_scale;
    float eps_z = min(GM_RAY_EPS_Z * step_scale, 0.9) / max(abs(rd.z), 1e-6);
    float eps_c = GM_RAY_EPS_C * step_scale;
    float za = ro.z + rd.z * s;
    vec4 ea = exp(-abs(za) * inv_hz);
    float av = 0.0;
    vec3 trans = vec3(1.0);
    vec3 acc = vec3(0.0);
    for (int i = 0; i < max_steps && s < s_out; i++) {
        vec3 pa = ro + rd * s;
        float ds = min(min(eps_s * max(s + GM_RAY_S0, abs(za) - GM_RAY_Z1), eps_z * (abs(za) + GM_RAY_H0)),
                       eps_c * (length(pa) + GM_RAY_RC0));
        // orçamento: se os passos que restam, crescendo geometricamente, não chegariam ao fim do
        // raio, aumenta a razão (no último passo isto dá exatamente o resto do raio)
        float sb0 = s + GM_RAY_S0;
        ds = max(ds, sb0 * exp2(log2((s_out + GM_RAY_S0) / sb0) / float(max_steps - i)) - sb0);
        float rest = s_out - s;
        ds = (ds > 0.75 * rest || i == max_steps - 1) ? rest : ds;
        float sm = max(s + ds * jitter, 1e-6);
        vec3 pm = ro + rd * sm;
        float zb = za + rd.z * ds;
        vec4 eb = exp(-abs(zb) * inv_hz);
        // discos: densidade de superfície no ponto × média vertical exata no passo
        // (braços avaliados uma vez por passo, para estrelas e poeira)
        float r2m = dot(pm.xy, pm.xy);
        float rm = sqrt(r2m);
        vec4 sp = gm_arm_terms(pm.xy, rm);
        vec4 sa = gm_arm_mean(rm);
        vec4 disk = gm_disk_surface_arms(pm.xy, rm, sp, sa) * gm_zavg(za, zb, ea, eb, hz);
        float bulge = gm_density_bulge(pm);
        float halo = gm_density_halo(pm);
        // poeira do passo (mag V); o ruído só é avaliado onde há poeira que importe
        float dav = 0.0;
        if (dust) {
            // poeira no plano e escala de altura local (com flare) no ponto do passo + nuvens próximas
            vec2 dp = gm_dust_plane_arms(r2m, rm, sp.w, sa.w);
            dav = (dp.x * gm_zavg1(za, zb, exp(-abs(za) / dp.y), exp(-abs(zb) / dp.y), dp.y) + gm_dust_clouds(pm)) * ds;
            if (dav > 1e-5) {
                dav *= exp(GM_DUST_NOISE_S * gm_dust_noise(pm)) * (1.0 / GM_DUST_NOISE_NORM);
            }
        }
        // magnitude absoluta de corte neste ponto → coordenada u da textura
        float m_cut = m_lim - 1.50514997832 * log2(sm * 0.1) - (av + 0.5 * dav);
        float u = ((m_cut - GM_FAINT_MV_MIN) * (1.0 / GM_FAINT_MV_STEP) + 0.5) * (1.0 / GM_FAINT_N);
        vec3 e = disk.x * textureLod(faint, vec2(u, 0.5 / 6.0), 0.0).rgb
               + disk.y * textureLod(faint, vec2(u, 1.5 / 6.0), 0.0).rgb
               + disk.z * textureLod(faint, vec2(u, 2.5 / 6.0), 0.0).rgb
               + disk.w * textureLod(faint, vec2(u, 3.5 / 6.0), 0.0).rgb
               + bulge * textureLod(faint, vec2(u, 4.5 / 6.0), 0.0).rgb
               + halo * textureLod(faint, vec2(u, 5.5 / 6.0), 0.0).rgb;
        // emissão + absorção: solução exata do passo homogêneo, ∫ T ds = ds·(T_a − T_b)/τ
        vec3 tau = ext_k * dav;
        vec3 tb = trans * exp(-tau);
        vec3 w = mix(trans * (1.0 - 0.5 * tau), (trans - tb) / max(tau, vec3(1e-6)), greaterThan(tau, vec3(1e-3)));
        acc += e * w * ds;
        trans = tb;
        av += dav;
        s += ds;
        za = zb;
        ea = eb;
    }
    return acc * (1.0 / (4.0 * GM_PI));
}
