# Linux 安装包构建

从此仓库提交构建 Debian 安装包。构建器读取 Git HEAD，因此应在完成并提交开发版本后执行：

```bash
python3 linux_package/build_deb.py --output /path/to/output
```

安装包提供 GTK/WebKit 桌面窗口、应用菜单和用户级后台服务。权重、ROS 2、GPU 环境均由配置文件及独立依赖目录管理。详情见 packaging/README.Debian.md。
