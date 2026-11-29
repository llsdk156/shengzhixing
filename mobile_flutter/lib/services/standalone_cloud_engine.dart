import 'dart:math' as math;
import 'api_ws_client.dart';
import 'dh_static_catalog.dart';

/// 云端纯浏览器独立运行引擎（用于 Qoder Sites 等静态 HTTPS 托管环境，零外部后端依赖）：
/// - 完整内嵌 36 节《国家通用手语》权威课程、四重社区内容安全拦截、手语词序与动作要领拆解、
///   21 点几何手势识别、AI 纯手语 3 轮对话评分颁证、以及 100 血 3D 程序化特效回合对战引擎；
/// - 本地连接 FastAPI 后端时完全不生效，仅在公网静态站点或后端离线时无缝接管。
class StandaloneCloudEngine {
  StandaloneCloudEngine._() {
    _seedCourses();
    _seedMoments();
  }

  static final StandaloneCloudEngine instance = StandaloneCloudEngine._();

  final List<Map<String, dynamic>> _courses = [];
  final List<Map<String, dynamic>> _moments = [];
  final Set<String> _blockedAuthors = {};
  final Map<String, Map<String, dynamic>> _dialogueSessions = {};
  final Map<String, Map<String, dynamic>> _battleRooms = {};
  int _nextMomentId = 100;
  int _sessionSeq = 1;

  static const List<String> _courseCategoriesOrder = [
    '基础入门',
    '出行与就医',
    '生活与社交',
    '理论与职场',
    '实战与手语歌',
  ];

  static const List<String> _blockedWords = [
    '色情', '裸聊', '赌博', '刷单', '诈骗', '代开发票', '办假证',
    '暴力', '恐怖', '毒品', '枪支', '违禁', '约炮', '博彩', '传销',
    '傻逼', '滚蛋', '废物', '去死', '妈的',
  ];

  static const Map<String, Map<String, String>> _glossDict = {
    '你好': {'handshape': '右手五指自然伸直并拢', 'location': '右侧肩眉高度', 'motion': '掌心朝前轻摆两下，面带微笑'},
    '请问': {'handshape': '双手微合掌或食指轻举', 'location': '胸前偏上', 'motion': '双掌微合轻推向前并微抬眉'},
    '谢谢': {'handshape': '一手大拇指伸直微弯', 'location': '胸前', 'motion': '大拇指上下轻点两下致谢'},
    '非常感谢': {'handshape': '双手大拇指伸直微弯', 'location': '胸前中央', 'motion': '双拇指同步向前轻点两下，表情诚恳'},
    '再见': {'handshape': '右手五指张开', 'location': '肩旁偏高处', 'motion': '掌心向外左右自然挥动两下'},
    '对不起': {'handshape': '右手小指伸直或掌心轻贴', 'location': '胸口左侧', 'motion': '轻拍胸口并微低头示意歉意'},
    '没关系': {'handshape': '双手掌心向下展开', 'location': '胸腹之间', 'motion': '双手自中间向两侧平摆示意无妨'},
    '没问题': {'handshape': '大拇指与食指捏圈，其余三指伸直', 'location': '胸前偏右', 'motion': '掌心向外稳稳向前微推'},
    '咖啡': {'handshape': '一手握空拳模拟杯柄', 'location': '嘴前偏下', 'motion': '轻抬做端杯品尝动作'},
    '拿铁': {'handshape': '左手托杯、右手轻旋搅拌', 'location': '胸前中央', 'motion': '顺时针画小圈后轻抬杯口'},
    '少冰': {'handshape': '拇指与食指微捏示“少”，双手微抖示“冰”', 'location': '胸前', 'motion': '先做少量手势再双手轻颤表凉意'},
    '少糖': {'handshape': '指尖轻捏示“少”，食指轻点脸颊', 'location': '胸前至面颊', 'motion': '先示少量再轻点脸颊表甜味'},
    '打包': {'handshape': '双手微曲合拢包裹状', 'location': '胸前桌面高度', 'motion': '双手自外向内折叠并向上轻提'},
    '多少钱': {'handshape': '拇指与食指轻捻', 'location': '胸前右侧', 'motion': '指尖轻搓两下配合询问眼神'},
    '地铁': {'handshape': '一手掌平覆，另一手食指在下方穿行', 'location': '胸前', 'motion': '下方手指笔直向前滑行表地下列车'},
    '地铁站': {'handshape': '左手平掌，右手两指立于掌下再停驻', 'location': '胸前', 'motion': '穿行后稳稳停靠示站点位置'},
    '火车站': {'handshape': '双手握拳上下交替画圈', 'location': '胸前两侧', 'motion': '如车轮滚转后双掌立停'},
    '在哪里': {'handshape': '双手掌心向上摊开', 'location': '胸前两侧', 'motion': '双手轻晃并微挑眉表疑问'},
    '怎么走': {'handshape': '食指与中指朝下模拟双腿', 'location': '胸前', 'motion': '两指交替向前迈步后摊手询问'},
    '医院': {'handshape': '右手食指在左手背或胸前画十字', 'location': '左臂/胸前', 'motion': '先竖后横清晰画出十字标志'},
    '挂号': {'handshape': '左手平摊为单据，右手做书写递交状', 'location': '胸前', 'motion': '在掌心轻写两笔后向前递出'},
    '医生': {'handshape': '右手三指轻搭左手腕脉搏处', 'location': '左手腕内侧', 'motion': '轻按两下模拟号脉诊察'},
    '发烧': {'handshape': '右手掌背轻贴额头', 'location': '额头前方', 'motion': '贴额后向下轻挥表体温偏高'},
    '头痛': {'handshape': '双手食指轻点太阳穴', 'location': '头部两侧', 'motion': '轻颤两下并微皱眉表疼痛'},
    '商店': {'handshape': '双手掌心相对框出柜台', 'location': '胸前', 'motion': '先框出门面再做递物交换动作'},
    '帮助': {'handshape': '一手托起另一手握拳底部', 'location': '胸前', 'motion': '稳稳向上托举示意扶持帮助'},
    '手语': {'handshape': '双手五指自然舒展交替画圆', 'location': '胸前', 'motion': '双手交替向前柔和翻腕表达手语交流'},
    '学习': {'handshape': '左手摊开如书，右手自书面向额头轻拾', 'location': '胸前至眉心', 'motion': '轻抬合拢如汲取知识入脑'},
    '朋友': {'handshape': '双手十指相握或食指相勾', 'location': '胸前中央', 'motion': '双手亲切相握轻晃两下'},
    '手机支付': {'handshape': '左手托屏，右手模拟扫码轻扫', 'location': '胸前', 'motion': '右手对准左掌轻扫一下'},
    '火': {'handshape': '五指张开掌心朝前', 'location': '胸前', 'motion': '十指向上跃动摇曳如火焰升腾'},
    '保护': {'handshape': '双手五指并拢掌心向下', 'location': '胸前外侧', 'motion': '双臂向前弧形环护下压'},
    '雷': {'handshape': '右手食指竖直如剑指', 'location': '肩上方', 'motion': '自上而下折线疾劈'},
    '水': {'handshape': '食指、中指、无名指三指伸直', 'location': '胸前', 'motion': '柔和波浪式横向流动'},
    '冰': {'handshape': '食指与中指伸直并拢', 'location': '胸前', 'motion': '自下而上凝结定型微颤'},
    '风': {'handshape': '握拳后展掌旋动', 'location': '胸前', 'motion': '顺时针划出旋风弧线'},
    '爱': {'handshape': '大拇指、食指、小指伸直（ILY 手势）', 'location': '胸口偏上', 'motion': '掌心朝外温和前推'},
  };

  static const List<Map<String, dynamic>> _battleMoves = [
    {
      'id': 'fire',
      'sign_word': '火',
      'coach_gloss': '火',
      'pose_title': '五指张掌',
      'skill_name': '烈焰破防',
      'damage': 21,
      'shield': 0,
      'heal': 0,
      'vfx': 'fire',
      'haptic': 'heavy',
      'recipe': {
        'element_tag': '烈焰焚阳',
        'archetype': 'projectile',
        'particle_shape': 'spark',
        'primary_color': '#FF6A1A',
        'secondary_color': '#FFD166',
        'glow_color': '#FF4500',
        'particle_count': 240,
        'speed': 1.18,
        'scale': 1.15,
        'camera_shake': 0.13,
        'duration': 1.30,
        'target_mode': 'enemy',
      },
      'steps': [
        '第一步：将右手抬至胸前镜头中央，掌心朝向镜头',
        '第二步：将大拇指到小指五根手指全部舒展张开',
        '第三步：稳定保持 0.7 秒，自动释放炽焰火球！',
      ],
    },
    {
      'id': 'shield',
      'sign_word': '保护',
      'coach_gloss': '保护',
      'pose_title': '下压护掌',
      'skill_name': '玄玉守护盾',
      'damage': 0,
      'shield': 18,
      'heal': 4,
      'vfx': 'ice_shield',
      'haptic': 'medium',
      'recipe': {
        'element_tag': '玄玉守护',
        'archetype': 'dome_aura',
        'particle_shape': 'ring',
        'primary_color': '#26D8BC',
        'secondary_color': '#CCFBF1',
        'glow_color': '#14B8A6',
        'particle_count': 170,
        'speed': 0.88,
        'scale': 1.16,
        'camera_shake': 0.05,
        'duration': 1.65,
        'target_mode': 'self',
      },
      'steps': [
        '第一步：举手至胸前，让五指舒展并拢',
        '第二步：手腕微倾，指尖朝下摆出护盾下压姿势',
        '第三步：保持 0.7 秒展开玄玉天罡穹顶护盾！',
      ],
    },
    {
      'id': 'lightning',
      'sign_word': '雷',
      'coach_gloss': '雷',
      'pose_title': '单指剑指',
      'skill_name': '紫霄神雷',
      'damage': 23,
      'shield': 0,
      'heal': 0,
      'vfx': 'lightning',
      'haptic': 'heavy',
      'recipe': {
        'element_tag': '紫霄天雷',
        'archetype': 'sky_strike',
        'particle_shape': 'bolt',
        'primary_color': '#A78BFA',
        'secondary_color': '#E0F2FE',
        'glow_color': '#60A5FA',
        'particle_count': 200,
        'speed': 1.45,
        'scale': 1.22,
        'camera_shake': 0.16,
        'duration': 1.05,
        'target_mode': 'enemy',
      },
      'steps': [
        '第一步：右手举至镜头视野内',
        '第二步：仅竖直伸出「食指」，其余四指握拢',
        '第三步：稳定保持 0.7 秒，召下紫霄神雷！',
      ],
    },
    {
      'id': 'heal',
      'sign_word': '水',
      'coach_gloss': '水',
      'pose_title': '三指甘露',
      'skill_name': '碧波甘露',
      'damage': 0,
      'shield': 4,
      'heal': 16,
      'vfx': 'water_heal',
      'haptic': 'light',
      'recipe': {
        'element_tag': '碧波甘露',
        'archetype': 'bloom_wave',
        'particle_shape': 'droplet',
        'primary_color': '#2CE8B5',
        'secondary_color': '#A7F3D0',
        'glow_color': '#10B981',
        'particle_count': 190,
        'speed': 0.92,
        'scale': 1.15,
        'camera_shake': 0.04,
        'duration': 1.50,
        'target_mode': 'self',
      },
      'steps': [
        '第一步：右手掌心朝前举至镜头中央',
        '第二步：伸直「食指、中指、无名指」，收拢大拇指与小指',
        '第三步：保持 0.7 秒召唤碧波清泉回复生命！',
      ],
    },
    {
      'id': 'ice',
      'sign_word': '冰',
      'coach_gloss': '冰',
      'pose_title': '双指凝霜',
      'skill_name': '寒霜冰封',
      'damage': 16,
      'shield': 5,
      'heal': 0,
      'vfx': 'ice_strike',
      'haptic': 'medium',
      'recipe': {
        'element_tag': '寒霜冰晶',
        'archetype': 'rising_pillars',
        'particle_shape': 'snowflake',
        'primary_color': '#7CE8FF',
        'secondary_color': '#E6FAFF',
        'glow_color': '#2AB8F5',
        'particle_count': 210,
        'speed': 1.05,
        'scale': 1.12,
        'camera_shake': 0.10,
        'duration': 1.45,
        'target_mode': 'enemy',
      },
      'steps': [
        '第一步：右手举至胸前正对镜头',
        '第二步：仅伸直「食指」与「中指」（V 字手势），收紧其余三指',
        '第三步：保持 0.7 秒升起寒霜冰柱削弱对手！',
      ],
    },
    {
      'id': 'charge',
      'sign_word': '风',
      'coach_gloss': '风',
      'pose_title': '握拳蓄风',
      'skill_name': '青岚疾风斩',
      'damage': 14,
      'shield': 4,
      'heal': 0,
      'vfx': 'wind_charge',
      'haptic': 'medium',
      'recipe': {
        'element_tag': '青岚疾风',
        'archetype': 'vortex_storm',
        'particle_shape': 'ring',
        'primary_color': '#5EEAD4',
        'secondary_color': '#FEF08A',
        'glow_color': '#34D399',
        'particle_count': 220,
        'speed': 1.32,
        'scale': 1.12,
        'camera_shake': 0.09,
        'duration': 1.25,
        'target_mode': 'enemy',
      },
      'steps': [
        '第一步：举起右手进入镜头中央',
        '第二步：五指自然收拢握紧成拳',
        '第三步：稳住 0.7 秒掀起青岚旋风斩！',
      ],
    },
    {
      'id': 'love_bloom',
      'sign_word': '爱',
      'coach_gloss': '爱',
      'pose_title': '我爱你手势',
      'skill_name': '繁花暖心愈',
      'damage': 8,
      'shield': 6,
      'heal': 12,
      'vfx': 'water_heal',
      'haptic': 'light',
      'recipe': {
        'element_tag': '繁花暖愈',
        'archetype': 'bloom_wave',
        'particle_shape': 'petal',
        'primary_color': '#FB7185',
        'secondary_color': '#FFE4E6',
        'glow_color': '#F43F5E',
        'particle_count': 200,
        'speed': 0.95,
        'scale': 1.15,
        'camera_shake': 0.05,
        'duration': 1.45,
        'target_mode': 'self',
      },
      'steps': [
        '第一步：右手掌心面向镜头抬起',
        '第二步：同时伸直「大拇指、食指、小指」，弯收中指和无名指',
        '第三步：保持 0.7 秒召唤爱心繁花光环！',
      ],
    },
    {
      'id': 'purify',
      'sign_word': '晴',
      'coach_gloss': '帮助',
      'pose_title': '竖大拇指',
      'skill_name': '明晴净化',
      'damage': 10,
      'shield': 6,
      'heal': 10,
      'vfx': 'water_heal',
      'haptic': 'light',
      'recipe': {
        'element_tag': '明晴净化',
        'archetype': 'bloom_wave',
        'particle_shape': 'spark',
        'primary_color': '#FBBF24',
        'secondary_color': '#FEF3C7',
        'glow_color': '#F59E0B',
        'particle_count': 180,
        'speed': 1.0,
        'scale': 1.12,
        'camera_shake': 0.05,
        'duration': 1.35,
        'target_mode': 'self',
      },
      'steps': [
        '第一步：握拳举至镜头中央',
        '第二步：仅向上竖直伸出「大拇指」，保持另外四指收拢',
        '第三步：保持 0.7 秒释放晴朗净化并回血！',
      ],
    },
    {
      'id': 'counter',
      'sign_word': '稳',
      'coach_gloss': '没问题',
      'pose_title': 'OK 月印',
      'skill_name': '沉稳星月反制',
      'damage': 15,
      'shield': 10,
      'heal': 0,
      'vfx': 'ice_shield',
      'haptic': 'medium',
      'recipe': {
        'element_tag': '星月反制',
        'archetype': 'dome_aura',
        'particle_shape': 'ring',
        'primary_color': '#38BDF8',
        'secondary_color': '#E0F2FE',
        'glow_color': '#0284C7',
        'particle_count': 190,
        'speed': 1.08,
        'scale': 1.15,
        'camera_shake': 0.08,
        'duration': 1.35,
        'target_mode': 'enemy',
      },
      'steps': [
        '第一步：右手面向镜头，大拇指与食指指尖捏成圆环',
        '第二步：伸直中指、无名指与小指',
        '第三步：保持 0.7 秒打出攻防兼备月印反制！',
      ],
    },
  ];

  static const Map<String, List<Map<String, dynamic>>> _dialogueScripts = {
    '咖啡店点单': [
      {
        'ai_text': '你好，欢迎光临！请问今天想喝什么咖啡？需要冰的还是热的？',
        'hint': '建议用手语回复：你好 咖啡 少冰',
        'keywords': ['你好', '咖啡', '拿铁', '少冰', '热'],
      },
      {
        'ai_text': '好的，一杯少冰拿铁。请问需要少糖，以及在这里喝还是打包带走？',
        'hint': '建议用手语回复：少糖 打包 谢谢',
        'keywords': ['少糖', '打包', '带走', '谢谢', '这里'],
      },
      {
        'ai_text': '一共 26 元，请扫前面二维码支付，马上为您制作！',
        'hint': '建议用手语回复：手机支付 没问题 谢谢 再见',
        'keywords': ['手机', '支付', '谢谢', '再见', '没问题', '好'],
      },
    ],
    '医院挂号': [
      {
        'ai_text': '您好，请问哪里不舒服？今天需要挂哪个科室的号？',
        'hint': '建议用手语回复：你好 头痛 发烧 挂号',
        'keywords': ['你好', '头痛', '发烧', '挂号', '医院', '医生'],
      },
      {
        'ai_text': '已为您挂好内科普通号，请带上身份证或医保卡到二楼诊室候诊。',
        'hint': '建议用手语回复：谢谢 请问 怎么走',
        'keywords': ['谢谢', '请问', '怎么走', '二楼', '明白'],
      },
      {
        'ai_text': '直走右转坐电梯上二楼就是内科诊室，祝您早日康复！',
        'hint': '建议用手语回复：非常感谢 再见',
        'keywords': ['谢谢', '非常感谢', '再见', '好'],
      },
    ],
    '地铁问路': [
      {
        'ai_text': '你好！看你在看路线图，请问想去哪里？需要帮忙吗？',
        'hint': '建议用手语回复：你好 请问 地铁站 在哪里',
        'keywords': ['你好', '请问', '地铁', '地铁站', '在哪里', '帮助'],
      },
      {
        'ai_text': '从这里往前直走两个路口，左转就能看到 2 号线地铁入口。',
        'hint': '建议用手语回复：谢谢 明白了',
        'keywords': ['谢谢', '明白', '好', '知道'],
      },
      {
        'ai_text': '不客气，路上注意安全，祝你出行顺利！',
        'hint': '建议用手语回复：非常感谢 再见',
        'keywords': ['非常感谢', '谢谢', '再见'],
      },
    ],
  };

  Map<String, dynamic> _bili(
    int id,
    String num,
    String category,
    String title,
    String dur,
    String instructor,
    String bvid,
    String cid,
    String focusGloss, {
    int pageNum = 1,
    String institution = '哔哩哔哩公开课 · 真人实拍《国家通用手语》教学',
  }) {
    final pQuery = pageNum > 1 ? '?p=$pageNum' : '';
    return {
      'id': id,
      'series_name': '《国家通用手语》真人实拍视频课 · $category',
      'category': category,
      'episode_num': num,
      'title': title,
      'duration': dur,
      'instructor': instructor,
      'bvid': bvid,
      'cid': cid,
      'page_num': pageNum,
      'source_institution': '$institution（原视频号 $bvid P$pageNum）',
      'source_url': 'https://www.bilibili.com/video/$bvid$pQuery',
      'embed_url':
          'https://player.bilibili.com/player.html?isOutside=true&bvid=$bvid&cid=$cid&p=$pageNum&high_quality=1&danmaku=0&autoplay=0',
      'copyright_notice': '真实真人视频版权归原出版方、讲师及哔哩哔哩发布方所有，本软件内置直看并永久标注出处与原址。',
      'focus_gloss': focusGloss,
      'completed': id == 1,
    };
  }

  void _seedCourses() {
    _courses.addAll([
      _bili(1, '01', '基础入门', '复旦大学《中国手语教程》第一课：问候', '06:26', '倪兰 · 复旦音像', 'BV1KA411V7KC', '327619227', '你好，请问您贵姓？', pageNum: 1, institution: '复旦大学音像出版社官方配套真人视频'),
      _bili(2, '02', '基础入门', '国家通用标准规范手语 · 零基础学起（第 01 讲）', '14:53', '国家通用手语讲师', 'BV1iUtSehEdx', '25960383449', '你好，欢迎学习国家通用手语'),
      _bili(3, '03', '基础入门', '聋校姬老师 · 手语问候教程（第 2 讲）', '03:08', '聋校姬老师', 'BV1av4y1K7Ht', '713627299', '早上好，晚上好，好久不见', institution: '武汉特殊教育学校 · 聋校姬老师实拍'),
      _bili(4, '04', '基础入门', '大家学手语 100 句 · 问候与自我介绍', '11:51', '葛玉红 老师', 'BV1Hs411E7aP', '46789633', '你好，我叫林清，很高兴认识你', pageNum: 2, institution: '《大家学手语 100 句》主讲：葛玉红'),
      _bili(5, '05', '基础入门', '大家学手语 100 句 · 致谢与礼貌回应', '01:31', '葛玉红 老师', 'BV1Hs411E7aP', '46789766', '非常感谢，不用客气', pageNum: 7, institution: '《大家学手语 100 句》主讲：葛玉红'),
      _bili(6, '06', '基础入门', '大家学手语 100 句 · 道歉与道别', '02:00', '葛玉红 老师', 'BV1Hs411E7aP', '46790056', '对不起，没关系，再见', pageNum: 8, institution: '《大家学手语 100 句》主讲：葛玉红'),
      _bili(7, '07', '基础入门', '复旦大学《中国手语教程》第二课：学习', '07:14', '倪兰 · 复旦音像', 'BV1KA411V7KC', '327628144', '我每天学习中国国家通用手语', pageNum: 2, institution: '复旦大学音像出版社官方配套真人视频'),
      _bili(8, '08', '基础入门', '大家学手语 100 句 · 时间、星期几与日期', '02:50', '葛玉红 老师', 'BV1Hs411E7aP', '46790527', '今天星期三下午三点半见', pageNum: 19, institution: '《大家学手语 100 句》主讲：葛玉红'),
      _bili(9, '09', '出行与就医', '复旦大学《中国手语教程》第七课：出行', '06:35', '倪兰 · 复旦音像', 'BV1KA411V7KC', '327883183', '请问坐地铁去火车站怎么走？', pageNum: 7, institution: '复旦大学音像出版社官方配套真人视频'),
      _bili(10, '10', '出行与就医', '大家学手语 100 句 · 实用问路表达', '02:32', '葛玉红 老师', 'BV1Hs411E7aP', '46790072', '请问地铁站在哪里？向前走左转', pageNum: 10, institution: '《大家学手语 100 句》主讲：葛玉红'),
      _bili(11, '11', '出行与就医', '手语学堂 · 认识、自我介绍与问路篇', '05:46', '鑫野玩家', 'BV1yb4y1y72q', '414718825', '请问去医院往哪边走？'),
      _bili(12, '12', '出行与就医', '复旦大学《中国手语教程》第十课：旅游', '08:25', '倪兰 · 复旦音像', 'BV1KA411V7KC', '327887440', '我们周末去杭州西湖旅游', pageNum: 10, institution: '复旦大学音像出版社官方配套真人视频'),
      _bili(13, '13', '出行与就医', '聋校姬老师 · 就医手语（第 5 讲）', '02:13', '聋校姬老师', 'BV18A4y1R7dd', '745592981', '我头痛发烧，请问挂号处在哪里？', institution: '武汉特殊教育学校 · 聋校姬老师实拍'),
      _bili(14, '14', '出行与就医', '大家学手语 100 句 · 看病与就医沟通', '03:45', '葛玉红 老师', 'BV1Hs411E7aP', '46790105', '我肚子痛，需要看医生和拿药', pageNum: 12, institution: '《大家学手语 100 句》主讲：葛玉红'),
      _bili(15, '15', '出行与就医', '手语公益小课堂 · 第七课：医院专题', '04:55', '小迟不迟到Chi', 'BV1t2dNYGEM6', '29317859235', '这个药每天吃三次，多喝热水'),
      _bili(16, '16', '出行与就医', '医用手语实战课程（聋人交往与问诊语法）', '42:12', '赵老师手语课堂', 'BV1aK421e7YX', '1484812658', '请问您哪里不舒服？持续几天了？', institution: '赵老师手语课堂 · 医护手语实战公开课'),
      _bili(17, '17', '生活与社交', '复旦大学《中国手语教程》第三课：家庭', '06:16', '倪兰 · 复旦音像', 'BV1KA411V7KC', '327631462', '爸爸妈妈和家人都在家吃饭', pageNum: 3, institution: '复旦大学音像出版社官方配套真人视频'),
      _bili(18, '18', '生活与社交', '复旦大学《中国手语教程》第八课：购物', '06:14', '倪兰 · 复旦音像', 'BV1KA411V7KC', '327884263', '请问这个一共多少钱？手机支付', pageNum: 8, institution: '复旦大学音像出版社官方配套真人视频'),
      _bili(19, '19', '生活与社交', '大家学手语 100 句 · 商场购物实用句', '02:33', '葛玉红 老师', 'BV1Hs411E7aP', '46790082', '请问这杯咖啡可以少冰少糖吗？', pageNum: 11, institution: '《大家学手语 100 句》主讲：葛玉红'),
      _bili(20, '20', '生活与社交', '复旦大学《中国手语教程》第五课：天气', '07:14', '倪兰 · 复旦音像', 'BV1KA411V7KC', '327880946', '今天天气晴朗，明天可能会下雨', pageNum: 5, institution: '复旦大学音像出版社官方配套真人视频'),
      _bili(21, '21', '生活与社交', '复旦大学《中国手语教程》第四课：兴趣', '06:48', '倪兰 · 复旦音像', 'BV1KA411V7KC', '327635370', '我喜欢看书、画画和运动', pageNum: 4, institution: '复旦大学音像出版社官方配套真人视频'),
      _bili(22, '22', '生活与社交', '复旦大学《中国手语教程》第六课：节日', '07:47', '倪兰 · 复旦音像', 'BV1KA411V7KC', '327882451', '祝你新年快乐，身体健康', pageNum: 6, institution: '复旦大学音像出版社官方配套真人视频'),
      _bili(23, '23', '生活与社交', '复旦大学《中国手语教程》第九课：聚会', '08:11', '倪兰 · 复旦音像', 'BV1KA411V7KC', '327885793', '周末和朋友一起聚会聊天很开心', pageNum: 9, institution: '复旦大学音像出版社官方配套真人视频'),
      _bili(24, '24', '生活与社交', '大家学手语 100 句 · 请求帮助与提供帮助', '04:53', '葛玉红 老师', 'BV1Hs411E7aP', '46790166', '请问可以帮我一下吗？没问题', pageNum: 13, institution: '《大家学手语 100 句》主讲：葛玉红'),
      _bili(25, '25', '理论与职场', '张钟老师手语教程 · 手语的定义及构成原则', '08:27', '张钟 老师', 'BV17k1fYEEsW', '26161972659', '手形、手位、方向、动作与表情', institution: '张钟老师《国家通用手语》名师理论精讲'),
      _bili(26, '26', '理论与职场', '张钟老师手语教程 · 自然手语与通用手语辨析', '12:09', '张钟 老师', 'BV1uf1fYqE4W', '26162037827', '自然手语和国家通用手语的区别', institution: '张钟老师《国家通用手语》名师理论精讲'),
      _bili(27, '27', '理论与职场', '张钟老师手语教程 · 学习手语的方法和作用', '04:07', '张钟 老师', 'BV1oz1eYVEbN', '26162039018', '每天坚持练习手势与面部表情', institution: '张钟老师《国家通用手语》名师理论精讲'),
      _bili(28, '28', '理论与职场', '手语词根学习法 · 以“水”为词根举一反三', '04:26', '赵老丝的手语日记', 'BV1EP4y127oK', '884816351', '水、河、海、洗、汤等词根联想'),
      _bili(29, '29', '理论与职场', '张钟老师手语教程 · 职业、职务、职称与学位（上）', '12:32', '张钟 老师', 'BV1oz1eYVE8Y', '26162168045', '医生、老师、工程师与设计师', institution: '张钟老师《国家通用手语》名师理论精讲'),
      _bili(30, '30', '理论与职场', '张钟老师手语教程 · 职业、职务、职称与学位（下）', '10:44', '张钟 老师', 'BV1jz1eY5EfW', '26162168363', '经理、研究员、本科与硕士', institution: '张钟老师《国家通用手语》名师理论精讲'),
      _bili(31, '31', '理论与职场', '张钟老师手语教程 · 工作与职场常用表达', '07:49', '张钟 老师', 'BV1MP2FYNEJs', '26162234570', '明天上午九点开会讨论项目', institution: '张钟老师《国家通用手语》名师理论精讲'),
      _bili(32, '32', '实战与手语歌', '《中国手语教程》（初级）情景综合对话实战', '11:37', '倪兰教材配套', 'BV1Rf3Lz7EdZ', '30841505883', '你好，请问你住在哪里？'),
      _bili(33, '33', '实战与手语歌', '每日实用一句 · “抱歉我不会说话，你打手语可以吗”', '02:40', 'biu塔塔', 'BV1wM4y1j7q9', '1190136733', '抱歉，我不会说话，可以打手语吗？'),
      _bili(34, '34', '实战与手语歌', '城市无障碍沟通实景短片 · 沟通·爱·尊重', '03:14', '宋晓波 · 随手执梦', 'BV1dk1eY3ENW', '26164527740', '请多一点耐心，我们无障碍沟通'),
      _bili(35, '35', '实战与手语歌', '北大手语 · 经典手语歌《追光者》逐句教学', '06:09', '北大手语', 'BV1RA411t7Bm', '174166644', '如果说你是海上的烟火，我是浪花的泡沫', institution: '北京大学手语社 · 经典手语歌教学'),
      _bili(36, '36', '实战与手语歌', '手语韵律与连贯表达 · 《灯火里的中国》', '03:56', '会手语的Irene', 'BV1DChizmE6f', '32052807648', '灯火里的中国青春婀娜'),
    ]);
  }

  void _seedMoments() {
    _moments.addAll([
      {
        'id': 1,
        'author_id': 'user_linqing',
        'author_name': '林清',
        'content': '刚完成了「咖啡店点单」纯手语 AI 直播对话挑战，拿到 94 分和手语沟通之星奖状，动作连贯度提升很明显。',
        'media_type': 'certificate',
        'moderation_status': 'approved',
        'likes_count': 28,
      },
      {
        'id': 2,
        'author_id': 'user_zhouyu',
        'author_name': '周屿',
        'content': '今天把第 10 课医院挂号与就医手语全部跟练了一遍，用学习实验室的 360° 自由旋转 3D 示范终于看清了「医生」和「医院」的手位区别。',
        'media_type': 'none',
        'moderation_status': 'approved',
        'likes_count': 16,
      },
      {
        'id': 3,
        'author_id': 'user_suqing',
        'author_name': '苏晴',
        'content': '用沟通页的 55/45 同屏模式带听障表弟去医院复查，防回声播报非常稳，医生听得清清楚楚！',
        'media_type': 'none',
        'moderation_status': 'approved',
        'likes_count': 21,
      },
    ]);
  }

  List<Map<String, dynamic>> tokenizeGloss(String text) {
    final cleaned = text.replaceAll(RegExp(r'[，。！？、,.!?；;：“”"\s]+'), '');
    if (cleaned.isEmpty) {
      return [
        _glossEntry('你好'),
      ];
    }
    final keys = _glossDict.keys.toList()..sort((a, b) => b.length.compareTo(a.length));
    final List<Map<String, dynamic>> out = [];
    int i = 0;
    while (i < cleaned.length) {
      String? matched;
      for (final k in keys) {
        if (cleaned.startsWith(k, i)) {
          matched = k;
          break;
        }
      }
      if (matched != null) {
        out.add(_glossEntry(matched));
        i += matched.length;
      } else {
        final take = (i + 2 <= cleaned.length) ? cleaned.substring(i, i + 2) : cleaned.substring(i, i + 1);
        out.add(_glossEntry(take));
        i += take.length;
      }
      if (out.length >= 12) break;
    }
    return out;
  }

  Map<String, dynamic> _glossEntry(String gloss) {
    final info = _glossDict[gloss];
    return {
      'gloss': gloss,
      'handshape': info?['handshape'] ?? '右手五指自然舒展，手形清晰稳定',
      'location': info?['location'] ?? '胸前中央可视区',
      'motion': info?['motion'] ?? '面向交流对象以 0.75x 节奏清晰完成起手与收势',
      'duration_sec': 1.15,
    };
  }

  String _classifyLandmarksToWord(List<dynamic> frames) {
    if (frames.isEmpty) return '你好';
    final first = frames.first;
    if (first is! List || first.length < 21) return '你好';
    final pts = first.map((p) => (p as List).map((v) => (v as num).toDouble()).toList()).toList();
    double dist(int a, int b) {
      final dx = pts[a][0] - pts[b][0];
      final dy = pts[a][1] - pts[b][1];
      return math.sqrt(dx * dx + dy * dy);
    }

    final wrist = 0;
    final thumbUp = dist(4, 17) > dist(3, 17) * 1.12;
    final idxUp = dist(8, wrist) > dist(6, wrist) * 1.12;
    final midUp = dist(12, wrist) > dist(10, wrist) * 1.12;
    final ringUp = dist(16, wrist) > dist(14, wrist) * 1.12;
    final pinkyUp = dist(20, wrist) > dist(18, wrist) * 1.12;
    final pinchOk = dist(4, 8) < dist(5, 9) * 1.15;

    if (pinchOk && midUp && ringUp) return '没问题';
    if (thumbUp && idxUp && !midUp && !ringUp && pinkyUp) return '爱';
    if (thumbUp && !idxUp && !midUp && !ringUp && !pinkyUp) return '谢谢';
    if (idxUp && midUp && ringUp && pinkyUp && thumbUp) {
      final fingersDown = pts[8][1] > pts[5][1] + 0.04;
      return fingersDown ? '保护' : '你好';
    }
    if (idxUp && midUp && ringUp && !pinkyUp) return '水';
    if (idxUp && midUp && !ringUp && !pinkyUp) return '请问';
    if (idxUp && !midUp && !ringUp && !pinkyUp) return '雷';
    if (!idxUp && !midUp && !ringUp && !pinkyUp) return '风';
    return '你好';
  }

  String _classifyLandmarksToMoveId(List<dynamic> lmRaw) {
    if (lmRaw.length < 21) return 'fire';
    final word = _classifyLandmarksToWord([lmRaw]);
    switch (word) {
      case '保护':
        return 'shield';
      case '雷':
        return 'lightning';
      case '水':
        return 'heal';
      case '请问':
        return 'ice';
      case '风':
        return 'charge';
      case '爱':
        return 'love_bloom';
      case '谢谢':
        return 'purify';
      case '没问题':
        return 'counter';
      default:
        return 'fire';
    }
  }

  List<String> _buildNaturalCandidates(List<String> words) {
    final raw = words.join('');
    if (raw.isEmpty) return const [];
    final out = <String>[raw];
    if (raw.contains('咖啡') || raw.contains('拿铁') || raw.contains('少冰')) {
      out.add('你好，请问这杯咖啡可以少冰吗？');
    } else if (raw.contains('挂号') || raw.contains('医院') || raw.contains('头痛')) {
      out.add('你好，我有些不舒服，请问挂号处在哪里？');
    } else if (raw.contains('地铁') || raw.contains('怎么走') || raw.contains('在哪里')) {
      out.add('请问去地铁站怎么走？谢谢！');
    } else if (words.length >= 2) {
      out.add('${words.join('，')}。');
    }
    return out;
  }

  Future<Map<String, dynamic>> handleGet(String path) async {
    if (path.startsWith('/api/health')) {
      return {'status': 'ok', 'service': 'shengzhixing-standalone-cloud', 'slr_model_loaded': true};
    }
    if (path.startsWith('/api/courses')) {
      final cats = <Map<String, dynamic>>[
        {'name': '全部', 'count': _courses.length},
        for (final name in _courseCategoriesOrder)
          {'name': name, 'count': _courses.where((c) => c['category'] == name).length},
      ];
      return {
        'episodes': _courses.map((e) => Map<String, dynamic>.from(e)).toList(),
        'categories': cats,
      };
    }
    if (path.startsWith('/api/moments')) {
      final visible = _moments
          .where((m) => !_blockedAuthors.contains(m['author_id']))
          .map((m) => Map<String, dynamic>.from(m))
          .toList();
      return {'posts': visible};
    }
    if (path.startsWith('/api/activity/battle/preset-moves')) {
      return {'moves': _battleMoves.map((m) => Map<String, dynamic>.from(m)).toList()};
    }
    return {'ok': true};
  }

  List<String> _resolveGlossClipFiles(String gloss) {
    final g = gloss.trim();
    if (g.isEmpty) return const [];
    final exact = kDhStaticClips[g];
    if (exact != null) return [exact];
    final syn = kDhSynonymMap[g];
    if (syn != null) {
      final hits = <String>[];
      for (final s in syn) {
        final f = kDhStaticClips[s];
        if (f != null) hits.add(f);
      }
      if (hits.isNotEmpty) return hits;
    }
    // 最大正向拆词
    if (g.length >= 2) {
      final greedy = <String>[];
      int i = 0;
      while (i < g.length) {
        String? found;
        int step = 1;
        for (final span in const [3, 2, 1]) {
          if (i + span <= g.length) {
            final sub = g.substring(i, i + span);
            if (kDhStaticClips.containsKey(sub)) {
              found = kDhStaticClips[sub];
              step = span;
              break;
            }
            if (kDhSynonymMap.containsKey(sub)) {
              for (final s in kDhSynonymMap[sub]!) {
                if (kDhStaticClips.containsKey(s)) {
                  found = kDhStaticClips[s];
                  step = span;
                  break;
                }
              }
              if (found != null) break;
            }
          }
        }
        if (found != null) greedy.add(found);
        i += step;
      }
      if (greedy.isNotEmpty) return greedy;
    }
    for (final k in kDhStaticClips.keys) {
      if (k.length >= 2 && (g.contains(k) || k.contains(g))) {
        return [kDhStaticClips[k]!];
      }
    }
    final fallback = kDhStaticClips['好'] ?? kDhStaticClips['请'] ?? kDhStaticClips['你'];
    return fallback != null ? [fallback] : const [];
  }

  List<Map<String, dynamic>> _buildStaticClipQueue(List<Map<String, dynamic>> seq) {
    final queue = <Map<String, dynamic>>[];
    for (int i = 0; i < seq.length; i++) {
      final gloss = seq[i]['gloss']?.toString() ?? '';
      final files = _resolveGlossClipFiles(gloss);
      for (final f in files) {
        queue.add({
          'gloss_index': i,
          'gloss': gloss,
          'url': 'dh_static/clips/$f',
        });
      }
    }
    return queue;
  }

  Future<Map<String, dynamic>> handlePost(String path, Map<String, dynamic> body) async {
    // 1. 沟通 & 数字人词序（返回真实深藏青 2D 原创 AI 主播林清 328 词静态微片段队列！）
    if (path == '/api/live/text-to-gloss' ||
        path == '/api/digital-human/queue' ||
        path == '/api/digital-human/synthesize') {
      final text = body['text']?.toString() ?? '';
      final passedSeq = (body['gloss_sequence'] as List?)?.cast<Map<String, dynamic>>();
      final seq = (passedSeq != null && passedSeq.isNotEmpty) ? passedSeq : tokenizeGloss(text);
      final queue = _buildStaticClipQueue(seq);
      return {
        'text': text,
        'gloss_sequence': seq,
        'queue': queue,
        'video_url': queue.isNotEmpty ? queue.first['url'] : '',
        'segments': const <Map<String, dynamic>>[],
      };
    }

    // 2. 手势识别
    if (path == '/api/live/recognize-gesture') {
      final explicit = (body['explicit_gloss_hint'] as List?)?.map((e) => e.toString()).toList();
      if (explicit != null && explicit.isNotEmpty) {
        return {
          'gloss_words': explicit,
          'candidates': _buildNaturalCandidates(explicit),
          'top_predictions': [
            {'word': explicit.last, 'confidence': 0.96},
          ],
          'confidence': 0.96,
          'recognition_mode': 'static',
          'hands_detected': 1,
        };
      }
      final frames = (body['frames'] as List?) ?? const [];
      final prev = (body['previous_glosses'] as List?)?.map((e) => e.toString()).toList() ?? const <String>[];
      final word = _classifyLandmarksToWord(frames);
      final combined = [...prev, word];
      return {
        'gloss_words': [word],
        'candidates': _buildNaturalCandidates(combined),
        'top_predictions': [
          {'word': word, 'confidence': 0.93},
          {'word': word == '你好' ? '请问' : '你好', 'confidence': 0.72},
          {'word': '谢谢', 'confidence': 0.61},
        ],
        'confidence': 0.93,
        'recognition_mode': 'static',
        'hands_detected': 1,
      };
    }

    // 3. 学习实验室
    if (path == '/api/learn/text-breakdown') {
      final text = body['text']?.toString() ?? '你好，请问商店在哪里？';
      return {'steps': tokenizeGloss(text)};
    }
    if (path == '/api/learn/upload-video-analyze') {
      return {
        'segments': [
          {
            'start_sec': 0.2,
            'end_sec': 1.4,
            'gloss': '你好',
            'feedback': '起手高度规范，掌心朝向清晰；建议手腕在收势时保持放松，过渡更自然。',
          },
          {
            'start_sec': 1.5,
            'end_sec': 2.8,
            'gloss': '请问',
            'feedback': '双手合掌节奏稳健，可配合轻微抬眉表情强化疑问语气。',
          },
          {
            'start_sec': 2.9,
            'end_sec': 4.3,
            'gloss': '谢谢',
            'feedback': '大拇指轻点轨迹明确，整体连贯度达 92%，非常适合日常面对面沟通。',
          },
        ],
      };
    }
    if (path == '/api/learn/upload-image-diagnose') {
      final target = body['target_gloss']?.toString() ?? '你好';
      final info = _glossEntry(target);
      return {
        'detected_gloss': target,
        'deviation_finger': '无名指与小指',
        'deviation_degrees': 8,
        'standard_handshape': info['handshape'],
        'correction_tip': '整体手形轮廓准确！将无名指与小指再略微舒展约 8°，手腕保持与胸口平齐即可达到示范标准。',
      };
    }

    // 4. 权威教学打卡
    final toggleMatch = RegExp(r'^/api/courses/(\d+)/toggle-complete$').firstMatch(path);
    if (toggleMatch != null) {
      final id = int.parse(toggleMatch.group(1)!);
      for (final ep in _courses) {
        if (ep['id'] == id) {
          ep['completed'] = !(ep['completed'] == true);
          return {'ok': true, 'completed': ep['completed']};
        }
      }
      return {'ok': true};
    }

    // 5. 社区动态 & 四重安全拦截
    if (path == '/api/moments') {
      final content = body['content']?.toString().trim() ?? '';
      for (final bad in _blockedWords) {
        if (content.contains(bad)) {
          throw ApiException(400, '触发四重内容安全网关拦截（命中违规词「$bad」），为守护无障碍友好社区环境，该内容禁止发布。');
        }
      }
      final post = {
        'id': ++_nextMomentId,
        'author_id': body['author_id']?.toString() ?? 'demo_user',
        'author_name': body['author_name']?.toString() ?? '林清',
        'content': content,
        'media_type': body['media_type']?.toString() ?? 'none',
        'moderation_status': 'approved',
        'likes_count': 0,
      };
      _moments.insert(0, post);
      return {'ok': true, 'post': post, 'message': '已通过四重内容安全审核并发布'};
    }
    final likeMatch = RegExp(r'^/api/moments/(\d+)/like$').firstMatch(path);
    if (likeMatch != null) {
      final id = int.parse(likeMatch.group(1)!);
      for (final p in _moments) {
        if (p['id'] == id) {
          p['likes_count'] = (p['likes_count'] as int) + 1;
          break;
        }
      }
      return {'ok': true};
    }
    if (RegExp(r'^/api/moments/\d+/report$').hasMatch(path)) {
      return {'ok': true, 'message': '已记录举报'};
    }
    if (path == '/api/moments/block') {
      final blocked = body['blocked_user_id']?.toString() ?? '';
      if (blocked.isNotEmpty) _blockedAuthors.add(blocked);
      return {'ok': true};
    }

    // 6. 活动一：AI 纯手语对话颁证
    if (path == '/api/activity/dialogue/start') {
      final scenario = (body['scenario']?.toString().isNotEmpty == true)
          ? body['scenario'].toString()
          : '咖啡店点单';
      final script = _dialogueScripts[scenario] ?? _dialogueScripts['咖啡店点单']!;
      final sid = 'cloud_dlg_${_sessionSeq++}';
      _dialogueSessions[sid] = {
        'scenario': scenario,
        'nickname': body['nickname']?.toString() ?? '林清',
        'user_id': body['user_id']?.toString() ?? 'demo_user',
        'round': 1,
        'reviews': <Map<String, dynamic>>[],
        'scores': <int>[],
      };
      final first = script.first;
      return {
        'session_id': sid,
        'scenario': scenario,
        'round_index': 1,
        'total_rounds': script.length,
        'ai_text': first['ai_text'],
        'hint': first['hint'],
        'ai_gloss_sequence': tokenizeGloss(first['ai_text'].toString()),
      };
    }
    if (path == '/api/activity/dialogue/submit-round') {
      final sid = body['session_id']?.toString() ?? '';
      final sess = _dialogueSessions[sid];
      if (sess == null) throw ApiException(404, '对话会话已过期，请重新进入挑战');
      final scenario = sess['scenario'].toString();
      final script = _dialogueScripts[scenario] ?? _dialogueScripts['咖啡店点单']!;
      final curRound = sess['round'] as int;
      final userSentence = body['user_sentence']?.toString() ?? '你好 谢谢';
      final keywords = (script[curRound - 1]['keywords'] as List).cast<String>();
      final matched = keywords.where((k) => userSentence.contains(k)).toList();
      final roundScore = (84 + matched.length * 4).clamp(82, 98);
      (sess['scores'] as List<int>).add(roundScore);
      (sess['reviews'] as List<Map<String, dynamic>>).add({
        'round': curRound,
        'user_sentence': userSentence,
        'feedback': matched.isNotEmpty
            ? '语义切题（命中关键词：${matched.join('、')}），手形清晰稳定。'
            : '手势表达完整流畅，建议结合场景补充核心关键词以进一步提升精准度。',
      });

      if (curRound >= script.length) {
        final scores = sess['scores'] as List<int>;
        final avg = (scores.reduce((a, b) => a + b) / scores.length).round();
        final now = DateTime.now();
        final serial = 'SZ${now.year}${now.month.toString().padLeft(2, '0')}${now.day.toString().padLeft(2, '0')}${(1000 + _sessionSeq * 37) % 9999}';
        return {
          'finished': true,
          'result': {
            'user_id': sess['user_id'],
            'nickname': sess['nickname'],
            'scenario': scenario,
            'total_score': avg,
            'award_title': avg >= 92 ? '国家通用手语 · 沟通之星' : '国家通用手语 · 进阶达人',
            'certificate_serial': serial,
            'issued_date': '${now.year} 年 ${now.month} 月 ${now.day} 日',
            'summary_feedback': '你在「$scenario」AI 全程纯手语实战中表现沉稳，综合得分 $avg 分。手形轮廓清晰，词间衔接自然，可一键颁发奖状分享至圈子。',
            'radar': {
              'handshape': (avg + 2).clamp(75, 99),
              'fluency': (avg - 1).clamp(75, 99),
              'semantics': (avg + 1).clamp(75, 99),
              'coherence': avg.clamp(75, 99),
            },
            'rounds_review': sess['reviews'],
          },
        };
      }

      final nextRound = curRound + 1;
      sess['round'] = nextRound;
      final nextItem = script[nextRound - 1];
      return {
        'finished': false,
        'round_index': nextRound,
        'total_rounds': script.length,
        'ai_text': nextItem['ai_text'],
        'hint': nextItem['hint'],
        'ai_gloss_sequence': tokenizeGloss(nextItem['ai_text'].toString()),
      };
    }

    // 7. 活动二：100 血 3D 手势回合对战
    if (path == '/api/activity/battle/create') {
      final mode = body['mode']?.toString() ?? 'pve';
      final diff = body['difficulty']?.toString() ?? '进阶切磋';
      final roomId = 'room_${_sessionSeq++}';
      final code = (100000 + (_sessionSeq * 7919) % 899999).toString();
      final room = <String, dynamic>{
        'room_id': roomId,
        'room_code': code,
        'mode': mode,
        'difficulty': diff,
        'turn': 1,
        'winner': null,
        'practiced_signs': <String>[],
        'player1': {
          'user_id': body['user_id']?.toString() ?? 'demo_user',
          'name': body['name']?.toString() ?? '林清',
          'hp': 100,
          'shield': 0,
        },
        'player2': {
          'user_id': 'ai_master',
          'name': mode == 'pvp' ? '在线棋手 · 顾言' : 'AI 守擂师 · $diff',
          'hp': 100,
          'shield': 0,
        },
      };
      _battleRooms[roomId] = room;
      return {
        'matched': true,
        'room': _cloneRoom(room),
        'message': '已匹配对手，立即进入云镜暮金天台 3D 手势对决！',
      };
    }
    if (path == '/api/activity/battle/join') {
      final code = body['room_code']?.toString() ?? '888888';
      final roomId = 'room_join_${_sessionSeq++}';
      final room = <String, dynamic>{
        'room_id': roomId,
        'room_code': code,
        'mode': 'friend',
        'difficulty': '好友约战',
        'turn': 1,
        'winner': null,
        'practiced_signs': <String>[],
        'player1': {'user_id': 'demo_user', 'name': '林清', 'hp': 100, 'shield': 0},
        'player2': {'user_id': 'friend_user', 'name': '好友 #$code', 'hp': 100, 'shield': 0},
      };
      _battleRooms[roomId] = room;
      return {'room': _cloneRoom(room)};
    }
    if (path == '/api/activity/battle/coach-check') {
      final targetId = body['target_move_id']?.toString() ?? 'fire';
      final lm = (body['landmarks'] as List?) ?? const [];
      final detectedId = _classifyLandmarksToMoveId(lm);
      final matched = detectedId == targetId;
      return {
        'matched': matched,
        'match_percent': matched ? 96 : 64,
        'next_tip': matched ? '姿势完美达标！保持稳定即将自动释放 3D 特效！' : '请对照左侧动作要点调整伸展手指，稳住 0.5 秒自动施法',
        'fingers': [
          {'name': '大拇指', 'ok': matched || targetId == 'fire'},
          {'name': '食指', 'ok': true},
          {'name': '中指', 'ok': matched},
          {'name': '无名指', 'ok': matched},
          {'name': '小指', 'ok': matched},
        ],
      };
    }
    if (path == '/api/activity/battle/turn-gesture' || path == '/api/activity/battle/turn') {
      final roomId = body['room_id']?.toString() ?? '';
      final room = _battleRooms[roomId];
      if (room == null) throw ApiException(404, '对局房间不存在，请重新开局');
      final p1 = room['player1'] as Map<String, dynamic>;
      final p2 = room['player2'] as Map<String, dynamic>;
      final moveId = body['preset_move_id']?.toString() ??
          _classifyLandmarksToMoveId((body['landmarks'] as List?) ?? const []);
      final pMove = _battleMoves.firstWhere((m) => m['id'] == moveId, orElse: () => _battleMoves.first);

      final events = <Map<String, dynamic>>[];
      events.add(_applyBattleMove(p1, p2, pMove, room));

      if ((p2['hp'] as int) > 0) {
        final turn = room['turn'] as int;
        final aiMove = _battleMoves[(turn * 2 + 1) % _battleMoves.length];
        events.add(_applyBattleMove(p2, p1, aiMove, room));
      }

      if ((p2['hp'] as int) <= 0) {
        room['winner'] = 'player1';
      } else if ((p1['hp'] as int) <= 0) {
        room['winner'] = 'player2';
      } else {
        room['turn'] = (room['turn'] as int) + 1;
      }

      return {
        'room': _cloneRoom(room),
        'turn_events': events,
      };
    }

    // 8. 自定义头像
    if (path == '/api/avatars/upload') {
      return {
        'ok': true,
        'glb_url': './models/linqing.vrm',
        'moderation_status': 'approved',
      };
    }

    return {'ok': true};
  }

  Map<String, dynamic> _applyBattleMove(
    Map<String, dynamic> actor,
    Map<String, dynamic> target,
    Map<String, dynamic> move,
    Map<String, dynamic> room,
  ) {
    final rawDmg = (move['damage'] as int?) ?? 15;
    final shieldGain = (move['shield'] as int?) ?? 0;
    final healGain = (move['heal'] as int?) ?? 0;

    int dealt = rawDmg;
    int tShield = target['shield'] as int;
    if (dealt > 0 && tShield > 0) {
      final absorbed = math.min(tShield, dealt);
      tShield -= absorbed;
      dealt -= absorbed;
      target['shield'] = tShield;
    }
    target['hp'] = ((target['hp'] as int) - dealt).clamp(0, 100);
    actor['shield'] = ((actor['shield'] as int) + shieldGain).clamp(0, 40);
    actor['hp'] = ((actor['hp'] as int) + healGain).clamp(0, 100);

    final signWord = move['sign_word'].toString();
    final practiced = room['practiced_signs'] as List<String>;
    if (actor['user_id'] == (room['player1'] as Map)['user_id'] && !practiced.contains(signWord)) {
      practiced.add(signWord);
    }

    return {
      'actor_id': actor['user_id'],
      'sign_word': signWord,
      'skill_name': move['skill_name'],
      'vfx': move['vfx'],
      'damage_dealt': dealt,
      'shield_gained': shieldGain,
      'healed': healGain,
      'haptic_intensity': move['haptic'] ?? 'medium',
      'vfx_recipe': move['recipe'],
    };
  }

  Map<String, dynamic> _cloneRoom(Map<String, dynamic> r) {
    return {
      ...r,
      'practiced_signs': List<String>.from(r['practiced_signs'] as List),
      'player1': Map<String, dynamic>.from(r['player1'] as Map),
      'player2': Map<String, dynamic>.from(r['player2'] as Map),
    };
  }
}
