import QtQuick

Rectangle {
    id: card
    property var cardData: ({rank: "A", suit: "♠", red: false, wild: false, joker: false, label: "♠A", code: -1})
    property bool compact: false
    property bool mini: false
    property bool publicPlay: false
    property bool highlighted: false
    property bool overlapped: false
    property int exposedWidth: 0
    property bool suppressLiftTransform: false
    property int displayWidth: 0
    property int displayHeight: 0
    transform: Translate {
        y: (!card.suppressLiftTransform && card.highlighted) ? -3 : 0
        Behavior on y { NumberAnimation { duration: 120; easing.type: Easing.OutQuad } }
    }
    readonly property bool dense: displayWidth > 0
    readonly property bool tiny: dense && displayWidth <= 20
    readonly property int spineWidth: overlapped
        ? (exposedWidth > 0
           ? Math.max(12, Math.min(width - 2, exposedWidth))
           : Math.max(15, Math.min(width - 2, Math.round(width * 0.44))))
        : width
    readonly property bool showFullOverlappedFace: overlapped && (exposedWidth <= 0 || exposedWidth >= width - 3)
    implicitWidth: dense ? displayWidth : publicPlay ? 28 : mini ? 38 : compact ? 47 : 86
    implicitHeight: dense ? displayHeight : publicPlay ? 42 : mini ? 52 : compact ? 65 : 122
    radius: tiny ? 3 : overlapped ? (height < 42 ? 4 : 6) : dense ? 5 : compact || mini ? 6 : 10
    clip: true

    gradient: Gradient {
        GradientStop {
            position: 0.0
            color: card.highlighted && card.overlapped
                ? (card.cardData.wild ? "#FFF8E3" : "#F5FFF9")
                : (card.cardData.wild ? "#FFFBF0" : "#FFFDF9")
        }
        GradientStop {
            position: 1.0
            color: card.highlighted && card.overlapped
                ? (card.cardData.wild ? "#F4E3B2" : "#E4F7EE")
                : (card.cardData.wild ? "#F6E7C1" : "#F1EAE0")
        }
    }

    border.color: card.highlighted ? Theme.accent
                : card.cardData.wild ? "#E3A336"
                : (Theme.dark ? "#B8B1A4" : "#CFC8BE")
    border.width: card.highlighted ? 2 : (card.cardData.wild ? 1.6 : 1)

    Accessible.role: Accessible.StaticText
    Accessible.name: card.cardData.label || "牌"

    readonly property color cardInk: card.cardData.red ? "#CC2E2E" : "#172530"

    // Subtle left-edge separation highlight so overlapped cards read like real layered cardstock
    Rectangle {
        visible: card.overlapped && !card.highlighted
        anchors.left: parent.left
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.margins: 1
        width: 1
        color: Qt.rgba(1, 1, 1, 0.72)
    }

    // Subtle bottom physical bevel
    Rectangle {
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: card.tiny ? 1 : 2
        color: card.highlighted ? Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.38)
             : card.cardData.wild ? Qt.rgba(0.89, 0.64, 0.21, 0.30)
             : Qt.rgba(0.08, 0.12, 0.16, 0.10)
    }

    // Top highlight stripe when recommended in hand
    Rectangle {
        visible: card.highlighted
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        height: card.tiny ? 2 : 3
        color: Theme.accent
    }

    Text {
        id: rankLabel
        objectName: "cardRank"
        x: card.overlapped ? 1 : (card.tiny ? 1 : card.dense ? 3 : card.publicPlay ? 3 : card.mini ? 4 : card.compact ? 6 : 9)
        y: card.overlapped ? (card.height < 42 ? 1 : (card.highlighted ? 4 : 3))
                           : (card.tiny ? 0 : card.dense ? 2 : card.publicPlay ? 2 : card.mini ? 2 : card.compact ? 4 : 6)
        width: card.overlapped ? Math.max(10, card.spineWidth - 1) : implicitWidth
        horizontalAlignment: card.overlapped ? Text.AlignHCenter : Text.AlignLeft
        text: card.overlapped && card.cardData.joker
            ? (card.cardData.red ? "大\n王" : "小\n王")
            : (card.cardData.rank || "")
        lineHeight: card.overlapped && card.cardData.joker ? 0.88 : 1.0
        font.family: card.cardData.joker ? Theme.family : "Segoe UI"
        font.letterSpacing: card.overlapped && String(card.cardData.rank || "").length >= 2 && !card.cardData.joker ? -0.9 : 0
        font.pixelSize: card.overlapped
            ? (card.cardData.joker
               ? (card.height < 42 ? 8 : 10)
               : (card.height < 42
                  ? (String(card.cardData.rank || "").length >= 2 ? 9 : 11)
                  : (String(card.cardData.rank || "").length >= 2 ? 12 : (card.spineWidth >= 18 ? 15 : 13))))
            : card.dense
                ? Math.max(8, Math.min(card.width >= 44 ? 22 : 18, Math.floor(card.width * (card.cardData.joker ? (card.width >= 44 ? 0.27 : 0.34) : (String(card.cardData.rank || "").length >= 2 ? 0.42 : 0.48)))))
                : card.cardData.joker ? (card.mini ? 10 : card.compact ? 11 : 17)
                : card.publicPlay ? 13 : card.mini ? 15 : card.compact ? 18 : 28
        font.weight: Font.Bold
        color: card.cardInk
    }

    Text {
        id: suitLabel
        objectName: "cardSuit"
        width: card.overlapped ? Math.max(10, card.spineWidth - 1) : implicitWidth
        horizontalAlignment: card.overlapped ? Text.AlignHCenter : Text.AlignLeft
        anchors.top: card.overlapped ? rankLabel.bottom : undefined
        anchors.topMargin: card.overlapped ? (card.cardData.joker ? 1 : (card.height < 42 ? -2 : -1)) : 0
        anchors.right: (card.overlapped || card.publicPlay) ? undefined : parent.right
        anchors.left: (card.overlapped || card.publicPlay) ? parent.left : undefined
        anchors.leftMargin: card.overlapped ? 1 : 3
        anchors.bottom: card.overlapped ? undefined : parent.bottom
        anchors.rightMargin: card.tiny ? 1 : card.dense ? 2 : card.mini ? 4 : 7
        anchors.bottomMargin: card.tiny ? 0 : card.dense ? 1 : card.mini ? 2 : 5
        text: card.cardData.joker ? (card.cardData.red ? "★" : "✦") : (card.cardData.suit || "")
        font.family: "Segoe UI Symbol"
        font.pixelSize: card.overlapped
            ? (card.cardData.joker
               ? (card.height < 42 ? 8 : 10)
               : (card.height < 42 ? 9 : (card.spineWidth >= 18 ? 13 : 11)))
            : card.dense
                ? Math.max(8, Math.min(card.height >= 60 ? 28 : 20, Math.floor(card.height * 0.42)))
                : card.publicPlay ? 16 : card.mini ? 18 : card.compact ? 25 : 44
        color: card.cardInk
        opacity: card.overlapped ? 0.96 : (card.tiny ? 0.95 : 0.88)
    }

    // Watermark large suit pip on the fully exposed front card of an overlapped poker fan
    Text {
        visible: card.showFullOverlappedFace && card.width >= 34 && card.height >= 48
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.rightMargin: 4
        anchors.bottomMargin: 3
        text: card.cardData.joker ? (card.cardData.red ? "★" : "✦") : (card.cardData.suit || "")
        font.family: "Segoe UI Symbol"
        font.pixelSize: Math.min(22, Math.floor(card.height * 0.36))
        color: card.cardInk
        opacity: 0.22
    }

    // Left-spine wildcard badge in overlapped mode (never hidden by neighbor card!)
    Rectangle {
        visible: card.overlapped && card.cardData.wild && card.height >= 44
        x: Math.max(1, Math.floor((card.spineWidth - width) / 2) + 1)
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 4
        width: Math.min(13, Math.max(11, card.spineWidth - 3))
        height: 12
        radius: 3
        color: "#E3A336"
        Text {
            anchors.centerIn: parent
            text: "配"
            font.family: Theme.family
            font.pixelSize: 8
            font.bold: true
            color: "#1B1306"
        }
    }

    Rectangle {
        visible: !card.overlapped && card.cardData.wild && (!card.dense || card.width >= 26)
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: card.dense ? (card.width >= 44 ? 3 : 2) : (card.compact ? 3 : 5)
        width: card.dense ? (card.width >= 44 ? 15 : 12) : 15
        height: card.dense ? (card.width >= 44 ? 15 : 12) : 15
        radius: 3
        color: "#E3A336"
        Text {
            anchors.centerIn: parent
            text: "配"
            font.family: Theme.family
            font.pixelSize: card.dense ? (card.width >= 44 ? 9 : 8) : 9
            font.bold: true
            color: "#1B1306"
        }
    }
}
